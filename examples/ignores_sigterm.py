"""A job that catches SIGTERM, keeps working, and is killed after the grace period.

Run it with:  whykilled run -- python examples/ignores_sigterm.py
then stop it the way an orchestrator would: SIGTERM first, SIGKILL some seconds later.
"""

import signal
import time


def on_term(signum, frame):
    print("got SIGTERM, saving a checkpoint that takes too long...", flush=True)


def save_checkpoint():
    time.sleep(0.05)


def train():
    step = 0
    while True:
        save_checkpoint()
        step += 1
        if step % 10 == 0:
            print(f"step {step}", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, on_term)
    print("training", flush=True)
    train()
