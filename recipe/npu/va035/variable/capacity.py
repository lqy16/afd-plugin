# SPDX-License-Identifier: Apache-2.0
"""Per-admission exception for requests larger than the entire step budget."""


class OversizeAdmission:
    def __init__(self, scheduler, budget):
        self.config = scheduler.scheduler_config
        self.budget = budget
        self.remaining = {}
        if self.config.enable_chunked_prefill:
            raise RuntimeError("Hot replay must start with chunking disabled")

    def consider(self, need, first):
        # Called immediately after VA's prefix lookup and bounded rewind.
        # Only start an oversize request on an empty step. Other WAITING
        # requests see the ordinary no-chunk policy, even on a tail step.
        self.config.enable_chunked_prefill = bool(
            first and not self.remaining and need > self.budget
        )

    def schedule(self, delegate, admitted, *args, **kwargs):
        try:
            result = delegate(*args, **kwargs)
        finally:
            self.config.enable_chunked_prefill = False
        for key, part in result.num_scheduled_tokens.items():
            if key in self.remaining:
                need = self.remaining.pop(key)
            elif key in admitted:
                need = admitted[key][2]
                if need > self.budget and part != self.budget:
                    raise RuntimeError(f"Oversize request did not start alone {key}")
                if need <= self.budget and part != need:
                    raise RuntimeError(f"Unexpected split {key}")
            else:
                raise RuntimeError(f"Missing admission for {key}")
            if need > part:
                self.remaining[key] = need - part
        return result
