# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project

"""Publish a filled DBO slot without waiting for an FFN peer."""

import torch

from .async_mega import AsyncMegaBuffer, Ticket


def async_attn_send(buffer: AsyncMegaBuffer, slot: int, layer: int) -> Ticket:
    state = buffer.attention_slot(slot)
    if state.pending is not None or state.rows is None:
        raise RuntimeError("Acquire the slot exactly once before sending")
    if not 0 <= layer < buffer.layers:
        raise ValueError("Layer outside the bound table")
    if torch.npu.current_stream().npu_stream != state.producer:
        raise RuntimeError("Send on the stream which acquired and filled this slot")
    if buffer.return_stream is None or (
        buffer.return_limit and buffer.return_issued >= buffer.return_limit
    ):
        raise RuntimeError("Start async_shard_return with sufficient jobs before Send")
    ticket = Ticket(buffer.rank, slot, state.generation + 1, layer, state.rows)
    buffer.endpoint.send(slot, ticket.tag)
    buffer.return_stream.post(slot, ticket.tag)
    buffer.return_issued += 1
    state.generation = ticket.generation
    state.pending = ticket
    state.last = torch.npu.Event()
    state.last.record()
    return ticket
