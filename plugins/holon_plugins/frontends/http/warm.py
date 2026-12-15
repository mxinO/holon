"""Warming a new conversation's shared prefix (`http.warm_prefix`). Agent clients start several conversations at once
(subagents), each first turn opening with the same long system prompt and tool definitions (`Chat.prefix`). Sent
together, each would prefill that prefix itself, none of it being cached yet; so the first to arrive sends the prefix
alone, as a prefill-only request (one greedy token, discarded), and every first turn with that prefix that arrives
while it runs waits for it too. Then they are submitted and the engine serves the prefix from its cache; their own
requests are unchanged.

A warmed prefix is not warmed again while the first turns that use it are served at least what the first one after
the warm was (`cached_tokens`, up to the prefix); served less, the cache has dropped it, and the next first turn warms
it again. Warms that the request after them did not hit at all, OFF_AFTER in a row, show that this deployment cannot
serve one (its prefix cache is off, or a recurrent model keeps no checkpoints): warming stops."""
from __future__ import annotations

import array
import asyncio
import dataclasses
import hashlib
import sys
import uuid
from collections import OrderedDict
from typing import TYPE_CHECKING

from holon.api import EngineClient, SamplingParams

if TYPE_CHECKING:
    from .pipeline import Chat

KEEP = 256              # warmed prefixes remembered (their keys: 16-byte digests)
OFF_AFTER = 3           # warms in a row that the next request did not hit at all


@dataclasses.dataclass(eq=False)
class Warmed:
    """One warm of a prefix: what the first turns after it are served (None until the first reports)."""

    key: bytes
    tokens: int
    served: int | None = None


class Warm:
    def __init__(self, client: EngineClient, min_tokens: int, counters: dict[str, int]) -> None:
        self.client, self.min_tokens, self.counters = client, min_tokens, counters
        self.on = min_tokens > 0
        self.warmed: OrderedDict[bytes, Warmed] = OrderedDict()
        self.running: dict[bytes, asyncio.Future[Warmed | None]] = {}
        self.missed = 0         # warms in a row the request after them did not hit
        counters["prefix_warms"] = 0

    async def ready(self, chat: Chat) -> Warmed | None:
        """Return once the chat's shared prefix is cached, warming it unless it is known to be: its warm (for
        `report`), or None if it is not warmed (shorter than `min_tokens`, warming off, or the warm failed)."""
        if not self.on or len(chat.ids) <= self.min_tokens or len(prefix := chat.prefix()) < self.min_tokens:
            return None
        key = hashlib.blake2b(array.array("q", prefix).tobytes(), digest_size=16).digest()
        if (warmed := self.warmed.get(key)) is not None:
            self.warmed.move_to_end(key)
            return warmed
        if key not in self.running:
            self.running[key] = asyncio.ensure_future(self._warm(key, prefix))
        return await asyncio.shield(self.running[key])  # a waiter that leaves (a disconnect) leaves it running

    def report(self, warmed: Warmed, cached: int) -> None:
        """A first turn's prefix hit; a report of a warm the cache has since dropped (and maybe warmed again) is
        ignored."""
        if self.warmed.get(warmed.key) is not warmed:
            return
        cached = min(cached, warmed.tokens)
        if warmed.served is None:
            self.missed = 0 if cached else self.missed + 1
            if self.missed == OFF_AFTER:
                self.on = False
                print(f"holon: prefix warming off: the requests after {OFF_AFTER} warms were not served from the "
                      "prefix cache", file=sys.stderr, flush=True)
            warmed.served = cached
        if cached < warmed.served or not cached:
            del self.warmed[warmed.key]

    async def _warm(self, key: bytes, prefix: list[int]) -> Warmed | None:
        reason = None
        try:
            async for d in self.client.generate(prefix, SamplingParams(temperature=0.0, max_tokens=1),
                                                f"warm-{uuid.uuid4().hex}"):
                reason = d.finish_reason or reason
        except Exception:  # noqa: BLE001 — not warmed; the waiting requests' own submissions meet the failure
            pass
        finally:
            del self.running[key]
        if reason not in ("stop", "length"):
            return None
        self.counters["prefix_warms"] += 1
        warmed = self.warmed[key] = Warmed(key, len(prefix))
        if len(self.warmed) > KEEP:
            self.warmed.popitem(last=False)
        return warmed
