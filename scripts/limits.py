"""Measure the limits that docs/details.md has numbers for: signals that come in quick succession,
jobs that print a great deal, and profiles.

    python scripts/limits.py busy|idle|flood|output|profile...

Each part runs small jobs under the `whykilled` of this Python, and without it, and takes one to
three minutes. `flood` needs a C compiler (cc). recorded/limits.log has the output of three
GitHub Actions machines that did nothing else.
"""

from __future__ import annotations

import json
import os
import platform
import random
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

UNDER = [sys.executable, "-m", "whykilled", "run", "-q"]
MEGABYTES = 200

COUNTS = """
import json, signal, time
got = {"count": 0, "term": None}
def count(*_):
    got["count"] += 1
def term(*_):
    got["term"] = time.time()
signal.signal(signal.SIGUSR1, count)
signal.signal(signal.SIGTERM, term)
print("ready", flush=True)
end = time.monotonic() + 100  # it does not wait for ever
while got["term"] is None and time.monotonic() < end:
    time.sleep(0.05)
time.sleep(0.5)  # for signals that come after it
print(json.dumps(got), flush=True)
"""

# Until the process that started it, the one with this id, is gone.
BUSY = """
import os, sys
while os.getppid() == int(sys.argv[1]):
    sum(range(100_000))
"""

SENDS = """
#include <signal.h>
#include <stdlib.h>
int main(int argc, char **argv) { while (kill(atoi(argv[1]), SIGTERM) == 0); return 0; }
"""

PRINTS = """
import os, sys
block = {block}
for _ in range({size} // len(block)):
    rest = memoryview(block)
    while rest:
        rest = rest[os.write(1, rest):]
"""

PROFILES = """
import cProfile, json, time
spent = []
for _ in range(20):
    time.sleep(0.3)  # until the sampler takes stacks again
    began = time.perf_counter()
    profile = cProfile.Profile()
    profile.enable()
    spent.append(time.perf_counter() - began)
    profile.disable()
print(json.dumps(spent))
"""


def start(argv: list[str], place: str, **how) -> subprocess.Popen:
    env = dict(os.environ, WHYKILLED_DIR=place)
    return subprocess.Popen(argv, env=env, stderr=subprocess.DEVNULL, start_new_session=True, **how)


def signalled(prefix: list[str], count: int, pause: float, seed: int) -> tuple[int, float, float]:
    """Send a job SIGUSR1 `count` times, about `pause` seconds apart, and then SIGTERM. How many
    signals did it not get, how many seconds late was the SIGTERM, and how far apart were they
    in fact?"""
    rnd = random.Random(seed)
    with tempfile.TemporaryDirectory() as place:
        argv = [*prefix, sys.executable, "-c", COUNTS]
        job = start(argv, place, stdout=subprocess.PIPE, text=True)
        assert job.stdout is not None and job.stdout.readline() == "ready\n"
        time.sleep(0.4)
        began = time.monotonic()
        for _ in range(count):
            job.send_signal(signal.SIGUSR1)
            time.sleep(pause * rnd.uniform(0.5, 1.5))
        apart = (time.monotonic() - began) / count
        sent = time.time()
        job.send_signal(signal.SIGTERM)
        got = json.loads(job.communicate(timeout=120)[0])
    return count - got["count"], got["term"] - sent, apart


def signals(rounds: int, *rates: tuple[int, float]) -> None:
    """The same with whykilled and without it, at the same time on the same machine."""
    ways = {"with whykilled": [*UNDER, "--"], "without": []}
    for count, pause in rates:
        results: dict[str, list[tuple[int, float, float]]] = {name: [] for name in ways}
        for seed in range(rounds):
            with ThreadPoolExecutor() as pool:
                runs = {
                    name: pool.submit(signalled, prefix, count, pause, seed)
                    for name, prefix in ways.items()
                }
            for name, run in runs.items():
                results[name].append(run.result())
        said = [
            f"{name} {sum(run[0] for run in done)} of {count * rounds} were lost, SIGTERM came "
            f"{max(run[1] for run in done):.2f} s late at most"
            for name, done in results.items()
        ]
        apart = statistics.mean(run[2] for done in results.values() for run in done)
        print(f"  a signal every {apart * 1000:.1f} ms: {'; '.join(said)}", flush=True)


def busy() -> None:
    """Signals on a machine that has far more to run than processors."""
    count = 10 * (os.cpu_count() or 1)
    print(f"signals beside {count} busy processes", flush=True)
    others = []
    try:
        for _ in range(count):
            others.append(subprocess.Popen([sys.executable, "-c", BUSY, str(os.getpid())]))
        signals(8, (60, 0.05), (100, 0.02), (150, 0.01))
    finally:
        for other in others:
            other.kill()


def idle() -> None:
    """Signals on a machine with nothing else to do."""
    print("signals with nothing else to do", flush=True)
    signals(5, (200, 0.002), (200, 0.001))


def flood() -> None:
    """Programs that send SIGTERM without any pause for as long as whykilled is there. The
    command ignores it and ends after 0.3 s. When does whykilled?"""
    with tempfile.TemporaryDirectory() as place:
        source, sender = Path(place, "send.c"), str(Path(place, "send"))
        source.write_text(SENDS)
        subprocess.run(["cc", "-O2", "-o", sender, str(source)], check=True)
        for senders in (1, 2):
            spent = []
            for number in range(40):
                go = Path(place, f"go{senders}-{number}")
                waits = 'trap "" TERM; echo > "$0"; sleep 0.3; exit 7'
                job = start([*UNDER, "--", "sh", "-c", waits, str(go)], place)
                while not go.exists():
                    assert job.poll() is None, "the job did not start"
                    time.sleep(0.005)
                began = time.monotonic()
                flood = [subprocess.Popen([sender, str(job.pid)]) for _ in range(senders)]
                try:
                    job.wait(10)
                except subprocess.TimeoutExpired:
                    pass
                spent.append(time.monotonic() - began)
                for other in flood:
                    other.kill()
                    other.wait()
                assert job.wait(60) == 7
            quick = [t for t in spent if t < 10]
            print(
                f"SIGTERM without a pause from {senders} C program{'s' * (senders > 1)}: "
                f"{len(spent)} runs, whykilled was there for more than 10 s in "
                f"{len(spent) - len(quick)}, else for {max(quick, default=0):.2f} s at most",
                flush=True,
            )


def output() -> None:
    """How long does it take until the reader of a pipe has all the output of a job?"""
    print(f"{MEGABYTES} MB of output through a pipe, the middle of 5 runs", flush=True)
    for name, block in (
        ("lines of 23 bytes", b"0123456789 abcdefghijk\n" * 2849),
        ("lines of 200 bytes", (b"x" * 199 + b"\n") * 327),
        ("without a line break", b"\0" * 65536),
    ):
        size = MEGABYTES * 1000000 // len(block) * len(block)
        said = []
        for way, prefix in (
            ("without whykilled", []),
            ("with --no-capture", [*UNDER, "--no-capture", "--"]),
            ("with whykilled", [*UNDER, "--"]),
        ):
            spent = []
            for _ in range(5):
                with tempfile.TemporaryDirectory() as place:
                    prints = PRINTS.format(block=repr(block), size=size)
                    script = Path(place, "prints.py")
                    script.write_text(prints)
                    began = time.monotonic()
                    argv = [*prefix, sys.executable, str(script)]
                    job = start(argv, place, stdout=subprocess.PIPE)
                    assert job.stdout is not None
                    left = size
                    while data := os.read(job.stdout.fileno(), 1 << 20):
                        left -= len(data)
                    assert job.wait() == 0 and left == 0
                    spent.append(time.monotonic() - began)
            said.append(f"{way} {statistics.median(spent):.2f} s")
        print(f"  {name}: {', '.join(said)}", flush=True)


def profile() -> None:
    """How long does it take to start a profile that comes after a pause?"""
    said = []
    for way, prefix in (("without whykilled", []), ("with whykilled", [*UNDER, "--"])):
        with tempfile.TemporaryDirectory() as place:
            argv = [*prefix, sys.executable, "-c", PROFILES]
            job = start(argv, place, stdout=subprocess.PIPE, text=True)
            spent = [1000 * t for t in json.loads(job.communicate(timeout=60)[0])]
        said.append(f"{way} {statistics.median(spent):.2f} ms, {max(spent):.2f} ms at most")
    print(f"the start of a profile after a pause, the middle of 20: {'; '.join(said)}", flush=True)


def main() -> None:
    parts = {part.__name__: part for part in (busy, idle, flood, output, profile)}
    chosen = sys.argv[1:]
    if not chosen or not set(chosen) <= set(parts):
        sys.exit(__doc__)
    model = ""
    if sys.platform.startswith("linux"):
        found = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())
        model = f", {found[1]}" if found else ""
    print(
        f"{platform.system()} {platform.release()}, {os.cpu_count()} processors{model}, "
        f"Python {platform.python_version()}"
    )
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # and what it has started ends
    for name in chosen:
        parts[name]()


if __name__ == "__main__":
    main()
