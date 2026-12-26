"""Measure what whykilled costs a Python job.

    python scripts/overhead.py [--rounds 30] [--seconds 0.4]

Eight things are measured.

1. The cost of one stack sample, timed inside a job whose main thread is parked at a known
   stack depth.
2. A CPU-bound loop inside one job that switches the sampler on and off between short
   slices. The CPU time per unit of work is compared pair by pair, so that whatever else
   the machine does hits both sides alike.
3. The same loop as whole runs: with the sampler at three intervals, and under
   `whykilled run`. Every such run has a run of plain `python` next to it, and the change
   in CPU time is taken pair by pair. The first row pairs `python alone` with itself:
   its interval is what this comparison cannot resolve.
4. A loop that prints lines to a pipe, because `whykilled run` copies the output through
   and makes a piped Python stdout line-buffered.
5. How long the sampler has to wait for the interpreter lock beside busy Python threads, and
   beside one that makes short system calls all the time, as the longest time between two
   samples. And whether its waiting slows those threads down, as the work they get done
   with the sampler and without it, pair by pair.
6. One os.fork(): the sampler stops before it and starts again after it, in the parent and
   in the child, and the child opens a record of its own.
7. The supervisor itself: start-up time, the CPU cost of one memory sample, its own memory
   and that of its witness processes.
8. On Linux, the address space of a Python process with the sampler and without it. It is
   what `ulimit -v` limits.

CPU time is process CPU time read inside the job, which includes the sampler thread. Only
forks and start-up are given in wall-clock time, as the best of many runs: on a busy machine
it measures the other jobs.
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from whykilled.probes import Probe
from whykilled.record import HOOK_NAME, RunWriter, list_runs, load_record
from whykilled.supervisor import HOOK_DIR, file_ids

CPU_LOOP = """
import sys, time

def leaf(n):
    total = 0
    for i in range(n):
        total += i * i % 7
    return total

def nest(depth, n):
    return leaf(n) if depth == 0 else nest(depth - 1, n)

def work(loops):
    total = 0
    for _ in range(loops):
        total += nest(20, 2000)   # a stack 22 frames deep
    return total

loops = int(sys.argv[1])
wall, cpu = time.perf_counter(), time.process_time()
work(loops)
print(time.perf_counter() - wall, time.process_time() - cpu, file=sys.stderr)
"""

PRINT_LOOP = """
import sys, time

lines = int(sys.argv[1])
wall, cpu = time.perf_counter(), time.process_time()
for i in range(lines):
    print("step", i, "loss", 1.0 / (i + 1))
sys.stdout.flush()
print(time.perf_counter() - wall, time.process_time() - cpu, file=sys.stderr)
"""

# Runs with the hook loaded and its own thread stopped, and calls the sampler directly.
ONE_SAMPLE = """
import sys, threading, time

sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]
sampler.pause()
ready, done = threading.Event(), threading.Event()

def park(depth):
    if depth > 1:
        return park(depth - 1)
    ready.set()
    done.wait()          # two more frames: Event.wait and Condition.wait

def bench():
    ready.wait()
    time.sleep(0.05)
    sampler.ident = threading.get_ident()
    best = float("inf")
    for _ in range(40):
        start = time.perf_counter()
        for _ in range(250):
            sampler.last_body = None      # write the whole sample every time
            sampler.write_and_wait(sampler.sample(), None, 0)
        best = min(best, (time.perf_counter() - start) / 250)
    print(best, file=sys.stderr)
    done.set()

thread = threading.Thread(target=bench)
thread.start()
park(int(sys.argv[1]) - 3)   # the module frame and the two wait frames make up the rest
thread.join()
"""

# Runs with the hook loaded, and switches its sampler on and off between short slices of
# the same work. Prints one line per pair: CPU seconds per unit of work with the sampler
# off and on, the units done and the samples taken while it was on.
PAIRED = """
import sys, time

sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]
taken = [0]
inner = sampler.sample

def counted(lag=0.0):
    taken[0] += 1
    return inner(lag)

sampler.sample = counted

def leaf(n):
    total = 0
    for i in range(n):
        total += i * i % 7
    return total

def nest(depth, n):
    return leaf(n) if depth == 0 else nest(depth - 1, n)

def work(seconds):
    cpu = time.process_time()
    end = time.perf_counter() + seconds
    units = 0
    while time.perf_counter() < end:
        nest(20, 2000)   # a stack 22 frames deep
        units += 1
    return units, time.process_time() - cpu

seconds, pairs = float(sys.argv[1]), int(sys.argv[2])
for pair in range(pairs):
    row = {}
    for sampling in ((True, False) if pair % 2 else (False, True)):
        if sampling:
            sampler.resume()
        else:
            sampler.pause()
        before = taken[0]
        units, cpu = work(seconds)
        row[sampling] = (cpu / units, units, taken[0] - before)
    print(row[False][0], row[True][0], row[True][1], row[True][2], file=sys.stderr)
"""

# Keeps a number of threads busy that all need the interpreter lock. Prints the time when
# they have all started, the time when they stop, and how often they did their work. With a
# fourth argument they make a system call each time. It gives the lock up for so short a time
# that a thread which waits for it can wake up too late.
BUSY_THREADS = """
import os, sys, threading, time

seconds, count, size = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
calls = len(sys.argv) > 4
together = threading.Barrier(count + 1)
done = []

def load():
    units = 0
    together.wait()
    end = time.time() + seconds
    while time.time() < end:
        sum(i * i for i in range(size))
        if calls:
            os.stat("/")
        units += 1
    done.append(units)

threads = [threading.Thread(target=load) for _ in range(count)]
for thread in threads:
    thread.start()
together.wait()
start = time.time()
for thread in threads:
    thread.join()
print(start, start + seconds, sum(done), file=sys.stderr)
"""

# Prints the wall-clock seconds from a fork until its child has ended and is collected.
FORKS = """
import os, sys, time

count = int(sys.argv[1])
time.sleep(0.1)
start = time.perf_counter()
for _ in range(count):
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
print((time.perf_counter() - start) / count, file=sys.stderr)
"""

Timing = tuple[float, float, int]  # CPU of the job, CPU of every process, stack samples
LINE_BUFFER = "the pipe that is made for the run"


def plain_env() -> dict[str, str]:
    env = dict(os.environ)
    for name in list(env):
        if name.startswith("WHYKILLED_") or name == "PYTHONPATH":
            del env[name]
    return env


def hook_env(run_dir: str, interval: str, line_buffer: bool = False) -> dict[str, str]:
    env = plain_env()
    os.makedirs(os.path.join(run_dir, HOOK_NAME), exist_ok=True)  # it shows that the run goes on
    env.update(PYTHONPATH=HOOK_DIR, WHYKILLED_RUN_DIR=run_dir, WHYKILLED_STACK_INTERVAL=interval)
    if line_buffer:
        env["WHYKILLED_LINEBUF"] = LINE_BUFFER
    return env


def run_captured(command: list[str], env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    """Like subprocess.run() with capture_output, and with the pipe's number for the hook."""
    if env.get("WHYKILLED_LINEBUF") != LINE_BUFFER:
        return subprocess.run(command, env=env, capture_output=True, text=True, check=True)
    reader, writer = os.pipe()
    env = {**env, "WHYKILLED_LINEBUF": file_ids([writer])}
    with (
        tempfile.TemporaryFile("w+") as errors,
        subprocess.Popen(command, env=env, stdout=writer, stderr=errors) as proc,
    ):
        os.close(writer)
        while os.read(reader, 32768):
            pass
        os.close(reader)
        code = proc.wait()
        errors.seek(0)
        text = errors.read()
    if code != 0:
        raise subprocess.CalledProcessError(code, command, stderr=text)
    return subprocess.CompletedProcess(command, code, "", text)


def children_cpu() -> float:
    times = os.times()
    return times.children_user + times.children_system


def count_samples(root: str) -> int:
    """Stack samples written under `root` since it was last emptied."""
    total = 0
    for path in Path(root).rglob("py-*.[01]"):
        for line in path.read_bytes().splitlines():
            total += line[:2] in (b"S ", b"= ")
        path.unlink()
    return total


class Bench:
    def __init__(self, tmp: str) -> None:
        self.python = sys.executable
        self.records = str(Path(tmp) / "records")
        self.hook_dir = str(Path(tmp) / "hook-run")
        os.mkdir(self.hook_dir)
        self.whykilled = [self.python, "-m", "whykilled", "run", "-q", "--dir", self.records]

    def timed(self, command: list[str], env: dict[str, str]) -> Timing:
        before = children_cpu()
        done = run_captured(command, env)
        every = children_cpu() - before
        _wall, cpu = done.stderr.split()[-2:]
        samples = count_samples(self.hook_dir) + count_samples(self.records)
        return float(cpu), every, samples

    def measure(self, configs: list[tuple], rounds: int) -> dict[str, list[Timing]]:
        results: dict[str, list[Timing]] = {name: [] for name, _, _ in configs}
        for number in range(rounds):
            shift = number % len(configs)
            for name, command, env in configs[shift:] + configs[:shift]:
                results[name].append(self.timed(command, env))
        return results


def cpu_bound(bench: Bench, rounds: int, seconds: float) -> None:
    script = str(Path(bench.hook_dir).parent / "cpu_loop.py")
    Path(script).write_text(CPU_LOOP)
    trial = min(bench.timed([bench.python, script, "300"], plain_env())[0] for _ in range(3))
    loops = str(max(100, int(300 * seconds / trial)))
    work = [bench.python, script, loops]
    again = "python alone, a second time"
    configs = [
        (again, work, plain_env()),
        ("sampler, a stack every 0.1 s", work, hook_env(bench.hook_dir, "0.1")),
        ("sampler, a stack every 0.01 s", work, hook_env(bench.hook_dir, "0.01")),
        ("sampler, a stack every 0.001 s", work, hook_env(bench.hook_dir, "0.001")),
        ("whykilled run (defaults)", [*bench.whykilled, "--", *work], plain_env()),
    ]
    changes: dict[str, list[float]] = {name: [] for name, _, _ in configs}
    samples: dict[str, list[int]] = {name: [] for name, _, _ in configs}
    alone: list[float] = []
    for number in range(rounds):
        shift = number % len(configs)
        for name, command, env in configs[shift:] + configs[:shift]:
            if number % 2:
                with_it = bench.timed(command, env)
                partner = bench.timed(work, plain_env())
            else:
                partner = bench.timed(work, plain_env())
                with_it = bench.timed(command, env)
            changes[name].append(100.0 * (with_it[0] / partner[0] - 1.0))
            samples[name].append(with_it[2])
            alone.append(partner[0])
    print(f"CPU-bound loop as whole runs ({loops} calls, each 22 frames deep)")
    print(f"  {rounds} runs of each configuration, each next to a run of `python alone`,")
    print(f"  which took {statistics.median(alone):.3f} s of CPU (median)")
    print("  change in the CPU time of the job against its partner: median, 95% interval")
    for name, _, _ in configs:
        mid, low, high = middle(changes[name])
        line = f"  {name:32} {mid:+6.2f}% [{low:+.2f}%, {high:+.2f}%]"
        if name != again:
            line += f"   {statistics.median(samples[name]):.0f} samples per run"
        print(line)
    print("  the first row is the same job twice: its interval is what this comparison")
    print("  cannot resolve\n")


def middle(values: list[float]) -> tuple[float, float, float]:
    """The median with a 95% interval for it, from the order of the values alone."""
    ordered = sorted(values)
    half, reach = len(ordered) / 2, 0.98 * len(ordered) ** 0.5
    low = ordered[max(0, int(half - reach))]
    high = ordered[min(len(ordered) - 1, int(half + reach))]
    return statistics.median(ordered), low, high


def paired(bench: Bench, pairs: int, seconds: float = 0.25, interval: str = "0.001") -> None:
    script = str(Path(bench.hook_dir).parent / "paired.py")
    Path(script).write_text(PAIRED)
    done = subprocess.run(
        [bench.python, script, str(seconds), str(pairs)],
        env=hook_env(bench.hook_dir, interval),
        capture_output=True,
        text=True,
        check=True,
    )
    count_samples(bench.hook_dir)
    rows = [[float(word) for word in line.split()] for line in done.stderr.splitlines()]
    rows = [row for row in rows if row[3] > 0]
    share = middle([100.0 * (on / off - 1.0) for off, on, _, _ in rows])
    cost = middle([1e6 * (on - off) * units / samples for off, on, units, samples in rows])
    rate = statistics.median(samples / (on * units) for _, on, units, samples in rows)
    print("CPU-bound loop with the sampler switched on and off in turn, inside one job")
    print(f"  {len(rows)} pairs of {seconds} s slices, a stack every {interval} s while it is on")
    print("  medians over the pairs, with a 95% interval for each median")
    print(
        f"  CPU time per unit of work with the sampler on: {share[0]:+.2f}% "
        f"[{share[1]:+.2f}%, {share[2]:+.2f}%] at {rate:.0f} samples per CPU second"
    )
    print(
        f"  per sample, with everything included: {cost[0]:.0f} microseconds "
        f"[{cost[1]:.0f}, {cost[2]:.0f}]"
    )
    at_default = [10 * value / 1e4 for value in cost]
    print(
        f"  at the default 10 samples per second: {at_default[0]:.3f}% of one core "
        f"[{at_default[1]:.3f}%, {at_default[2]:.3f}%]\n"
    )


def printing(bench: Bench, rounds: int, small: int, large: int) -> None:
    script = str(Path(bench.hook_dir).parent / "print_loop.py")
    Path(script).write_text(PRINT_LOOP)
    names = [
        "python alone",
        "line-buffered stdout, no supervisor",
        "whykilled run (defaults)",
        "whykilled run --keep-buffering",
    ]
    best: dict[int, dict[str, Timing]] = {}
    for lines in (small, large):
        work = [bench.python, script, str(lines)]
        configs = [
            (names[0], work, plain_env()),
            (names[1], work, hook_env(bench.hook_dir, "0.1", True)),
            (names[2], [*bench.whykilled, "--", *work], plain_env()),
            (names[3], [*bench.whykilled, "--keep-buffering", "--", *work], plain_env()),
        ]
        results = bench.measure(configs, rounds)
        best[lines] = {
            name: (min(r[0] for r in rows), min(r[1] for r in rows), 0)
            for name, rows in results.items()
        }
    print(f"printing lines to a pipe: CPU per extra line, from the best of {rounds} runs")
    print(f"at {small} and at {large} lines")
    print(f"  {'configuration':37} {'in the job':>12} {'all processes':>14}")
    for name in names:
        job = (best[large][name][0] - best[small][name][0]) / (large - small)
        every = (best[large][name][1] - best[small][name][1]) / (large - small)
        print(f"  {name:37} {1e6 * job:9.2f} us {1e6 * every:11.2f} us")
    print()


def one_sample(bench: Bench) -> None:
    script = str(Path(bench.hook_dir).parent / "one_sample.py")
    Path(script).write_text(ONE_SAMPLE)
    env = hook_env(bench.hook_dir, "3600")
    costs = {}
    for depth in (22, 100):
        runs = []
        for _ in range(5):
            done = subprocess.run(
                [bench.python, script, str(depth)], env=env, capture_output=True, text=True
            )
            done.check_returncode()
            runs.append(float(done.stderr.split()[-1]))
            count_samples(bench.hook_dir)
        costs[depth] = min(runs)
    print("one stack sample, built and written to the record (best of 5 runs of 10000 samples)")
    for depth, cost in costs.items():
        share = 100 * cost * 10
        print(
            f"  main thread {depth:3d} frames deep: {1e6 * cost:6.1f} microseconds, "
            f"{share:.3f}% of one core at 10 samples per second"
        )
    print()


def beside_threads(bench: Bench, runs: int, seconds: float) -> None:
    script = str(Path(bench.hook_dir).parent / "busy_threads.py")
    Path(script).write_text(BUSY_THREADS)
    print("stack samples beside busy Python threads, with a stack due every 0.1 s")
    print(f"  {runs} runs of {seconds:g} s each, and as many without the sampler")
    for busy, size, calls in ((1, 2000, 0), (2, 2000, 0), (3, 2000, 0), (1, 2000, 1), (1, 200, 1)):
        command = [bench.python, script, str(seconds), str(busy), str(size), *["calls"] * calls]
        counts, gaps, work, apart = [], [], [], []
        for run in range(runs):
            units = {}
            for sampled in (bool(run % 2), not run % 2):  # in turn, whatever the machine does
                env = hook_env(bench.hook_dir, "0.1") if sampled else plain_env()
                done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
                start, end, units[sampled] = (float(word) for word in done.stderr.split()[-3:])
                if not sampled:
                    apart.append(1e6 * seconds / units[False])
                    continue
                (job,) = load_record(Path(bench.hook_dir)).py.values()
                times = [s.t for s in job.samples if start < s.t < end]
                counts.append(len(times))
                edges = [start, *times, end]
                gaps.append(max(later - t for t, later in zip(edges, edges[1:], strict=False)))
                count_samples(bench.hook_dir)
            work.append(100 * (units[True] / units[False] - 1))
        name = f"{busy} busy thread{'s' if busy > 1 else ''}"
        if calls:
            name += f", a system call every {statistics.median(apart):.0f} us"
        print(f"  {name}")
        print(
            f"    {statistics.median(counts):.0f} samples per run, longest time without one: "
            f"{statistics.median(gaps):.2f} s (median), {max(gaps):.2f} s (worst)"
        )
        mid, low, high = middle(work)
        print(f"    work done, against none beside: {mid:+.2f}% [{low:+.2f}%, {high:+.2f}%]")
    print()


def forking(bench: Bench, runs: int, count: int = 200) -> None:
    command = [bench.python, "-c", FORKS, str(count)]
    hooked = {**hook_env(bench.hook_dir, "0.1"), "WHYKILLED_FAULTHANDLER": "1"}
    configs = {"without the sampler": plain_env(), "beside the sampler": hooked}
    best = dict.fromkeys(configs, float("inf"))
    for _ in range(runs):
        for name, env in configs.items():
            done = subprocess.run(command, env=env, capture_output=True, text=True, check=True)
            best[name] = min(best[name], float(done.stderr.split()[-1]))
        count_samples(bench.hook_dir)
    print("one os.fork(), until its child has ended and is collected: wall clock,")
    print(f"best of {runs} runs of {count} forks")
    for name, cost in best.items():
        print(f"  {name:20} {1000 * cost:7.2f} ms")
    print()


def witness_memory(probe: Probe, supervisor: int, command: int) -> list[int]:
    """The bytes that each witness process has for itself alone.

    What a forked process still shares with whykilled is whykilled's, and a memory limit
    counts it once.
    """
    if probe.mac is not None:
        children = [pid for pid in probe.mac.children(supervisor) if pid != command]
        return [probe.mac.memory(pid)[1] for pid in children]
    sizes = []
    for pid in Path(f"/proc/{supervisor}/task/{supervisor}/children").read_text().split():
        if int(pid) != command:
            text = Path(f"/proc/{pid}/smaps_rollup").read_text()
            private = re.findall(r"^Private_(?:Clean|Dirty): +(\d+) kB", text, re.M)
            sizes.append(1024 * sum(int(number) for number in private))
    return sizes


def supervisor(bench: Bench) -> None:
    def startup(command: list[str], env: dict[str, str], n: int = 25) -> float:
        times = []
        for _ in range(n):
            start = time.perf_counter()
            subprocess.run(command, env=env, check=True, capture_output=True)
            times.append(time.perf_counter() - start)
        return min(times)

    nothing = [bench.python, "-c", "pass"]
    alone = startup(nothing, plain_env())
    hooked = startup(nothing, hook_env(bench.hook_dir, "0.1"))
    wrapped = startup([*bench.whykilled, "--", *nothing], plain_env())
    count_samples(bench.hook_dir)
    print("start-up of `python -c pass`, wall clock, best of 25")
    print(f"  python alone         {1000 * alone:7.1f} ms")
    print(f"  with the sampler     {1000 * hooked:7.1f} ms")
    print(f"  under whykilled run  {1000 * wrapped:7.1f} ms\n")

    # One memory sample, as the supervisor takes it: read the numbers, append them to the
    # record. Timed here as CPU time of this process, around a sleeping command.
    proc = subprocess.Popen([*bench.whykilled, "--", "sleep", "600"], env=plain_env())
    time.sleep(2.5)
    probe = Probe()
    size = probe.sample(proc.pid).get("child")
    writer = RunWriter(Path(tempfile.mkdtemp(dir=Path(bench.hook_dir).parent)))
    costs = []
    for _ in range(5):
        start = time.process_time()
        for _ in range(200):
            row = {"t": round(time.time(), 3)}
            row.update(probe.sample(proc.pid))
            writer.sample(row)
        costs.append((time.process_time() - start) / 200)
    writer.close()
    command = load_record(list_runs(Path(bench.records))[-1]).child_pid
    witnesses = witness_memory(probe, proc.pid, command)
    proc.terminate()  # whykilled passes the SIGTERM on to `sleep`
    proc.wait()
    cost = min(costs)
    print("supervisor")
    print(
        f"  one memory sample: {1e6 * cost:.0f} microseconds of CPU, "
        f"{100 * cost * 2:.3f}% of one core at the default 2 samples per second"
    )
    if size:
        kind = "physical footprint" if probe.mem_kind == "footprint" else "resident memory"
        print(f"  its own {kind}: {size / (1 << 20):.1f} MiB")
    kind = "physical footprint" if probe.mac is not None else "private memory"
    sizes = " and ".join(f"{size / (1 << 20):.1f} MiB" for size in witnesses)
    print(f"  {kind} of its witness processes: {sizes}")


def address_space(bench: Bench) -> None:
    code = "import time; time.sleep(0.5); print(open('/proc/self/status').read())"
    print("\naddress space of a Python process that does nothing (VmSize)")
    for name, env in (
        ("without the sampler", plain_env()),
        ("beside the sampler", hook_env(bench.hook_dir, "0.1")),
    ):
        done = subprocess.run([bench.python, "-c", code], env=env, capture_output=True, text=True)
        done.check_returncode()
        size = int(re.search(r"^VmSize:\s+(\d+) kB", done.stdout, re.M)[1])
        print(f"  {name:20} {size / 1024:7.1f} MiB")
    count_samples(bench.hook_dir)


def cpu_model() -> str:
    if sys.platform == "darwin":
        command = ["sysctl", "-n", "machdep.cpu.brand_string"]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()
    found = re.search(r"^model name\s*: (.+)$", Path("/proc/cpuinfo").read_text(), re.M)
    return found[1] if found else platform.machine()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--seconds", type=float, default=0.4, help="CPU time of one loop run")
    parser.add_argument("--lines", type=int, default=100_000, help="lines of the short print run")
    parser.add_argument("--pairs", type=int, default=400, help="on/off pairs of slices")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="whykilled-overhead-") as tmp:
        bench = Bench(tmp)
        print(f"{platform.platform()}, Python {platform.python_version()}, {os.cpu_count()} CPUs")
        print(f"CPU: {cpu_model()}")
        print(f"load average at the start: {os.getloadavg()[0]:.1f}\n")
        one_sample(bench)
        paired(bench, args.pairs)
        cpu_bound(bench, args.rounds, args.seconds)
        printing(bench, max(5, args.rounds // 3), args.lines, 3 * args.lines)
        beside_threads(bench, max(3, args.rounds // 3), 5.0)
        forking(bench, args.rounds)
        supervisor(bench)
        if sys.platform.startswith("linux"):
            address_space(bench)
        print(f"\nload average at the end: {os.getloadavg()[0]:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
