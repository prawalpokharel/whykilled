"""A job that keeps every record it loads, until something stops it.

    whykilled run -- python examples/leak.py            # 16 MiB every 0.1 s, up to 1 GiB
    whykilled run -- python examples/leak.py 32 0.05 4096

Arguments: MiB per batch, seconds each batch takes to load, MiB at which to give up.
Meant for a place with a memory limit, such as `docker run --memory=256m`.
"""

import sys
import time

MIB = 1 << 20


def load_batch(cache, mib, seconds):
    for _ in range(mib):
        time.sleep(seconds / mib)  # stands in for reading one record from disk
        cache.append(b"x" * MIB)  # a record of 1 MiB, filled, so every page is really used


def train(step_mib, seconds, cap_mib):
    cache = []
    held = 0
    while held < cap_mib:
        load_batch(cache, step_mib, seconds)
        held += step_mib
        print(f"holding {held} MiB", flush=True)
    print(f"reached {cap_mib} MiB without being killed", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    train(
        int(args[0]) if args else 16,
        float(args[1]) if len(args) > 1 else 0.1,
        int(args[2]) if len(args) > 2 else 1024,
    )
