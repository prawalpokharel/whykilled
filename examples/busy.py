"""A CPU-bound job that runs until something stops it.

    whykilled run -- python examples/busy.py [PID_FILE]

It prints its process id, and writes it to PID_FILE when one is named, so that another
shell can send it a signal: `kill -9 <pid>`.
"""

import os
import sys


def crunch(n):
    total = 0
    for i in range(n):
        total += i * i
    return total


def work():
    step = 0
    while True:
        crunch(300_000)
        step += 1
        if step % 20 == 0:
            print(f"step {step}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as fh:
            fh.write(str(os.getpid()))
    print(f"working (pid {os.getpid()})", flush=True)
    work()
