"""A fixed number of drafts per step by how many requests run (docs/dev/m04-spec.md D7) and their temperature
(docs/dev/v1-per-temp-k.md), from the deployment's plugin options:

- `spec.k`: `"<k>"`, or a table `"<rows>:<k>,<rows>:<k>,…"` read as "from this many running requests on, k" (e.g.
  `"1:3,3:2"`: k = 3 for one or two requests, 2 from three on); optionally followed by `";t1=<k or table>"`, the k of
  a step whose running requests all sample at temperature 1 or above (e.g. `"3;t1=2"`). A step with any other request
  (greedy, or a lower temperature) takes the first table, so that request's k never depends on the t1 one;
- `spec.fallback`: `n` > 0 makes a step plain decoding (k = 0) when no running request has had a real draft in its last
  n steps (a drafter that often finds nothing, such as prompt lookup); the drafter keeps drafting on those steps, so
  the first hit turns speculation back on. Only for such drafters: one that drafts on verify steps alone (a draft
  head, MTP) would never turn it back on.
"""
from __future__ import annotations

CLASSES = {"t1": 1.0}                      # the classes `spec.k` may name after its first table: their least T


def _table(spec: str) -> list[tuple[int, int]]:
    if ":" not in spec:
        return [(1, int(spec))]
    pairs = sorted((int(rows), int(k)) for rows, k in (item.split(":") for item in spec.split(",")))
    if pairs[0][0] != 1 or any(k < 0 for _, k in pairs):
        raise ValueError(f"spec.k {spec!r}: a table from 1 running request on, k >= 0")
    return pairs


def parse(spec: str) -> dict[str, list[tuple[int, int]]]:
    """`spec.k`'s tables by class: "" (every request) and each class named after it (`CLASSES`)."""
    first, *named = spec.split(";")
    tables = {"": _table(first)}
    for part in named:
        cls, eq, table = part.partition("=")
        if not eq or cls not in CLASSES or cls in tables:
            raise ValueError(f"spec.k {spec!r}: after the first table, {' or '.join(CLASSES)}=<table>, once each")
        tables[cls] = _table(table)
    return tables


class Plugin:
    def register(self, regs) -> None:
        pass

    def build(self, ctx):
        opts = ctx.options.get("plugins", {})
        return FixedK(parse(str(opts.get("spec.k", "3"))), int(opts.get("spec.fallback", 0)))


class FixedK:
    def __init__(self, tables: dict[str, list[tuple[int, int]]], fallback: int) -> None:
        self.tables, self.fallback = tables, fallback
        self.dry: dict[int, int] = {}          # per request (by id): consecutive steps without a real draft

    def k(self, seqs) -> int:
        hot = "t1" in self.tables and seqs and all(s.params.temperature >= CLASSES["t1"] for s in seqs)
        table = self.tables["t1" if hot else ""]
        k = next((k for rows, k in reversed(table) if len(seqs) >= rows), 0)
        if self.fallback:
            self.dry = {id(s): self.dry.get(id(s), 0) for s in seqs}          # finished requests drop out
            if seqs and all(n >= self.fallback for n in self.dry.values()):
                return 0
        return k

    def ks(self) -> set[int]:
        """The k values this policy may answer (the engine captures a graph per width): every table's, and 0 with a
        fallback."""
        return {k for table in self.tables.values() for _, k in table} | ({0} if self.fallback else set())

    def observe(self, seq, k: int, n_draft: int, n_accept: int) -> None:
        if self.fallback:
            self.dry[id(seq)] = 0 if n_draft else self.dry.get(id(seq), 0) + 1
