"""A job that gets SIGKILL from another process while it is busy.

Run it with:  whykilled run -- python examples/killed_from_outside.py
"""

import os
import subprocess
import sys
import time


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
    delay = sys.argv[1] if len(sys.argv) > 1 else "2"
    # Stand-in for whatever kills a real job from outside: a watchdog, an operator, a platform.
    subprocess.Popen(["sh", "-c", f"sleep {delay}; kill -9 {os.getpid()}"])
    print(f"working (pid {os.getpid()})", flush=True)
    time.sleep(0.1)
    work()
