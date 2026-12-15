"""`holon serve` started from a given lock file, whatever code its units pin (docs/dev/v1-long-context.md, step 5).

Between a change to the code and the propagation round that re-pins the locks, `holon serve` serves a lock pinning
other code (outdated) unverified, starting once, only when no current lock exists, and serves without a lock
after its one failed start. A measurement of a lock's deployment on the new code (a context ladder's
candidate: the card's newest lock with the rung's flags) starts from that lock here instead, along the same path as
`holon serve` (the lock's settings under the flags, fitted to the machine's memory); the code it runs is the
checkout's, not the code the lock pins. Bench only: never a way to serve.

    python bench/serve_lock.py <lock file> <holon serve's arguments: model, flags>
"""
from __future__ import annotations

import pathlib
import sys

from holon.core import cli, plans


def main() -> None:
    path = pathlib.Path(sys.argv[1])
    lock = plans.read(path)

    def find_lock(directory, source, fp, current) -> tuple:
        print(f"holon: starting from {path} (bench/serve_lock.py: the code its units pin is not checked)",
              file=sys.stderr, flush=True)
        return lock, False, path

    cli.find_lock = find_lock
    cli.main(["serve", *sys.argv[2:]])


if __name__ == "__main__":
    main()
