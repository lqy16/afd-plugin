"""Single-node 4A4F UBMEM endpoint and two independent DBO slot lifetimes."""

import os
from pathlib import Path
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.distributed as dist

from .. import _C

(
    ATTENTION,
    OWNERS,
    SLOTS,
    CAPACITY,
    LAYERS,
    HIDDEN,
    TOPK,
    LOCAL,
    NBYTES,
    RECEIPT_WORDS,
) = _C._async_dims
MAX_GENERATION = (1 << 32) - 1
DEFAULT_CLAMP = 10.0
SOURCE_ORDERS = ("contiguous", "interleaved")
COMBINE_TRANSPORTS = ("urma",)
Pair = tuple[torch.Tensor, torch.Tensor]
Layer = tuple[Pair, Pair]


def profile_enabled() -> bool:
    value = os.environ.get("AFD_DG_FFN_PROFILE", "0")
    if value not in ("0", "1"):
        raise ValueError("AFD_DG_FFN_PROFILE must be 0 or 1")
    return value == "1"


def selected_transport(override: str | None) -> str:
    if override is not None:
        return override
    return os.environ.get("AFD_DG_COMBINE_TRANSPORT", "urma")


class Inputs(NamedTuple):
    x: torch.Tensor
    x_sf: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor


@dataclass(frozen=True)
class Ticket:
    source: int
    slot: int
    generation: int
    layer: int
    rows: int

    @property
    def tag(self) -> int:
        return _C._async_ticket(self.generation, self.layer, self.rows)


@dataclass
class Slot:
    inputs: Inputs
    generation: int = 0
    rows: int | None = None
    pending: Ticket | None = None
    last: torch.npu.Event | None = None
    producer: int | None = None


class AsyncMegaBuffer:
    """Construct collectively, bind packed weights once and drain together.

    Ranks 0..3 serve attention. Ranks 4..7 own consecutive groups of 96 experts.
    A slot has a single host producer. FFN submissions use one stream per F.
    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        *,
        attn_ranks_per_dp: int = 1,
        clamp: float = DEFAULT_CLAMP,
        union_store: dist.Store | None = None,
        attention_group: dist.ProcessGroup | None = None,
        source_order: str | None = None,
        combine_transport: str | None = None,
    ):
        if group.size() != ATTENTION + OWNERS or not 0 <= group.rank() < group.size():
            raise ValueError("Expected an ordered A0..3,F0..3 HCCL group")
        self.group = group
        self.rank = group.rank()
        self.device = torch.npu.current_device()
        # Agree before registering memory, including on invalid settings. No
        # host collective or environment lookup in Send, FFN or Recv.
        width = attn_ranks_per_dp
        if source_order is None:
            source_order = os.environ.get("AFD_DG_SOURCE_ORDER", "interleaved")
        transport = selected_transport(combine_transport)
        self.ffn_profile = profile_enabled()
        config = [
            3 + int(self.ffn_profile),
            width if type(width) is int and width in (1, 2, 4) else 0,
            SOURCE_ORDERS.index(source_order) + 1
            if source_order in SOURCE_ORDERS
            else 0,
            COMBINE_TRANSPORTS.index(transport) + 1
            if transport in COMBINE_TRANSPORTS
            else 0,
        ]
        self.union_store = union_store
        backend = group._get_backend(torch.device("npu"))
        if union_store is None:
            local = torch.tensor(config, dtype=torch.int32, device="npu")
            configs = torch.empty(
                group.size() * len(config), dtype=torch.int32, device="npu"
            )
            dist.all_gather_into_tensor(configs, local, group=group)
            agreed = configs.view(group.size(), -1).cpu().tolist()
            name = backend.get_hccl_comm_name(self.rank)
        else:
            # The VA035 workers have separate four-rank default groups. Use
            # their common TCPStore to bootstrap the eight AIV peer mappings
            # without issuing an AICPU collective on the union communicator.
            union_store.set(f"config/{self.rank}", bytes(config))
            agreed = [list(union_store.get(f"config/{i}")) for i in range(group.size())]
            name = backend.get_hccl_comm_name(self.rank, init_comm=True)
            self._barrier("comm")
        if 0 in config or any(item != config for item in agreed):
            raise ValueError(
                "Ranks must agree on AFD_DG_FFN_PROFILE, attn_ranks_per_dp (1/2/4), "
                f"AFD_DG_SOURCE_ORDER {SOURCE_ORDERS}, "
                f"AFD_DG_COMBINE_TRANSPORT {COMBINE_TRANSPORTS}, "
                f"got {width}/{source_order}/{transport}: {agreed}"
            )
        self.source_order = source_order
        self.combine_transport = transport
        self.attn_ranks_per_dp = width
        self.dp_size = ATTENTION // width
        self.dp_id = self.rank // width if self.rank < ATTENTION else None
        self.cp_rank = self.rank % width if self.rank < ATTENTION else None
        self.endpoint = _C._AsyncEndpoint(self.rank, name, clamp, width)
        self.endpoint.interleaved = source_order == "interleaved"
        if transport == "urma":
            self.endpoint.init_urma(self._exchange_ports)
        self.return_stream = None
        self.return_limit = self.return_issued = 0
        self.a_group = attention_group
        self.slots = (
            [Slot(Inputs(*self.endpoint.inputs(i))) for i in range(SLOTS)]
            if self.rank < ATTENTION
            else []
        )
        self.layers = 0
        self.serial = 0
        self.consumer: int | None = None
        self.closed = False
        torch.npu.synchronize()
        self._barrier("registered")
        # The eight-rank URMA registration is shared by Send and FFN.
        # Use the four-A bootstrap only for the independent CCU communicator.
        if union_store is None:
            self.a_group = dist.new_group(ranks=list(range(ATTENTION)), backend="hccl")
            if self.rank < ATTENTION:
                dist.all_reduce(local, group=self.a_group)
                torch.npu.synchronize()
                a_name = self.a_group._get_backend(
                    torch.device("npu")
                ).get_hccl_comm_name(self.rank)
        elif self.rank < ATTENTION:
            if (
                attention_group is None
                or attention_group.rank() != self.rank
                or attention_group.size() != ATTENTION
            ):
                raise ValueError("Expected an ordered four-rank A group")
            a_name = attention_group._get_backend(
                torch.device("npu")
            ).get_hccl_comm_name(self.rank, init_comm=True)
        if self.rank < ATTENTION:
            from .async_shard_return import ReturnService

            self.return_service = ReturnService(self, [a_name])
        self._barrier("returns")

    def _exchange_ports(self, port: int) -> list[int]:
        # VA035 has two default process groups, so the port exchange must
        # use the same eight-rank Store as the peer mapping handshake.
        size = self.group.size()
        if self.union_store is not None:
            self.union_store.set(f"dg/urma/{self.rank}", str(port))
            return [int(self.union_store.get(f"dg/urma/{i}")) for i in range(size)]
        local = torch.tensor([port], dtype=torch.int32, device="npu")
        ports = torch.empty(size, dtype=torch.int32, device="npu")
        dist.all_gather_into_tensor(ports, local, group=self.group)
        return ports.cpu().tolist()

    def _barrier(self, phase: str) -> None:
        if self.union_store is None:
            dist.barrier(group=self.group)
            return
        keys = [f"dg/{phase}/{i}" for i in range(self.group.size())]
        self.union_store.set(keys[self.rank], "1")
        self.union_store.wait(keys)

    def join_return(self) -> tuple[int, int]:
        if (
            self.return_stream is None
            or not self.return_limit
            or self.return_limit != self.return_issued
        ):
            raise RuntimeError("Only join a fully submitted finite return service")
        self.return_stream.synchronize()
        a, b, error = self.endpoint.return_state()
        if error:
            raise RuntimeError(f"ShardReturn failure {error}")
        self.return_stream = None
        return a, b

    def dp_members(self, dp: int) -> tuple[int, ...]:
        """Physical A ranks for an FFN logical queue's DP."""
        if not 0 <= dp < self.dp_size:
            raise ValueError("Invalid attention DP")
        start = dp * self.attn_ranks_per_dp
        return tuple(range(start, start + self.attn_ranks_per_dp))

    def bind_weights(self, layers: Sequence[Layer]) -> None:
        """Supply DG-transformed L1/L2 pairs, shared on A and routed on F."""
        if self.closed or self.layers or not 1 <= len(layers) <= LAYERS:
            raise ValueError("Bind once with one to forty ordered layers")
        self.endpoint.bind(list(layers))
        torch.npu.synchronize()
        self.layers = len(layers)

    def check_active(self) -> None:
        if self.closed or not self.layers or self.device != torch.npu.current_device():
            raise RuntimeError("Closed, unbound or incorrect current NPU")
        if _C.get_dry_run():
            raise RuntimeError("Use precompile_async for compile-only operation")

    def attention_slot(self, index: int) -> Slot:
        self.check_active()
        if not 0 <= index < len(self.slots):
            raise ValueError("Expected attention rank and slot 0 or 1")
        return self.slots[index]

    def acquire(self, slot: int, rows: int) -> Inputs:
        """Return a writable FP8 snapshot. Fill and publish on the current stream."""
        state = self.attention_slot(slot)
        if not 0 <= rows <= CAPACITY:
            raise ValueError("Expected a CP shard within the registered row capacity")
        if state.rows is not None or state.generation >= MAX_GENERATION:
            raise RuntimeError("Slot busy or generation exhausted")
        stream = torch.npu.current_stream()
        if state.last is not None:
            stream.wait_event(state.last)
        state.rows = rows
        state.producer = stream.npu_stream
        return Inputs(*(tensor[:rows] for tensor in state.inputs))

    def finish(self) -> None:
        """A signals close only after its last Recv. F finishes already posted work."""
        self.check_active()
        if any(s.rows is not None for s in self.slots):
            raise RuntimeError("Drain all outstanding tickets before shutdown")
        if self.rank < ATTENTION:
            stream = torch.npu.current_stream()
            for s in self.slots:
                if s.last is not None:
                    stream.wait_event(s.last)
            if self.return_stream is not None and self.return_limit:
                self.join_return()
            self.endpoint.send(0, 0)
        torch.npu.synchronize()
        if self.rank < ATTENTION:
            a, b, error = self.endpoint.return_state()
            if error or [a >> 32, b >> 32] != [s.generation for s in self.slots]:
                raise RuntimeError("Incomplete shard returns")
            self.return_stream = None
        # The finite offline run has drained every queue. Copy once per
        # rank, outside timing, and never wait on a still-preposted FFN.
        folder = os.environ.get("AFD_TIMING_DIR")
        if folder:
            path = Path(folder)
            path.mkdir(parents=True, exist_ok=True)
            words = 128 if self.rank < ATTENTION else 64
            target = path / f"rank{self.rank}.bin"
            raw = self.endpoint.timing().view(-1, words)
            records = max(s.generation for s in self.slots) * SLOTS if self.slots else self.serial
            raw[:records].cpu().numpy().tofile(target)
        self._barrier("finished")
        if self.rank < ATTENTION:
            self.return_service.close()
        self.closed = True
