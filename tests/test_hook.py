"""The in-process hook, exercised in real child interpreters."""

from __future__ import annotations

import ast
import itertools
import operator
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from conftest import USES_UP_ITS_STACK, crashes, wait_for
from whykilled.record import load_record
from whykilled.supervisor import HOOK_DIR, HOOK_NAME, file_ids

SPIN = """
import time

def spin():
    print("ready", flush=True)
    while True:
        sum(range(1000))

def main():
    spin()

main()
"""


# For a program that has to get stacks: it goes on until it has them. Beside a busy thread the
# sampler waits for the interpreter lock, and how long that takes depends on the machine.
STACKS = """
import glob, os, time

def stacks():
    # how many of this process are in its record
    count = 0
    for path in glob.glob(os.path.join(os.environ["WHYKILLED_RUN_DIR"], "py-%d.*" % os.getpid())):
        with open(path, "rb") as file:
            count += sum(line[:2] in (b"S ", b"= ") for line in file)
    return count

def compute_until(enough):  # two more than there are: the first can be of what came before
    end = time.monotonic() + 30
    while stacks() < enough and time.monotonic() < end:
        sum(range(100_000))
"""


def hook_env(run_dir, **extra):
    Path(run_dir, HOOK_NAME).mkdir(parents=True, exist_ok=True)  # it is there until the run ends
    env = dict(os.environ)
    env["PYTHONPATH"] = HOOK_DIR
    env["WHYKILLED_RUN_DIR"] = str(run_dir)
    env["WHYKILLED_STACK_INTERVAL"] = "0.01"
    env.pop("WHYKILLED_DEBUG", None)
    env.update(extra)
    return env


def run_script(tmp_path, source, *args, flags=(), timeout=60, **extra):
    script = tmp_path / "job.py"
    script.write_text(source)
    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    done = subprocess.run(
        [sys.executable, *flags, str(script), *args],
        env=hook_env(run_dir, **extra),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return done, run_dir


def funcs(sample, tid=None):
    """The functions of a thread, innermost first. There are none in a sample from before the
    first line of the script or from the exit of the interpreter."""
    tid = next(iter(sample.threads), None) if tid is None else tid
    return [frame.func for frame in sample.threads.get(tid, ())]


def test_hook_source_keeps_to_python_37_syntax():
    source = (Path(HOOK_DIR) / "sitecustomize.py").read_text()
    ast.parse(source, feature_version=(3, 7))


def test_samples_carry_function_file_and_line(tmp_path):
    source = """
import time

def inner():
    deadline = time.time() + 0.6
    while time.time() < deadline:
        pass

def outer():
    inner()

outer()
"""
    end = """
for _ in range(20):
    if stacks() < 5:
        outer()
"""
    done, run_dir = run_script(tmp_path, source + STACKS + end)
    assert done.returncode == 0, done.stderr
    records = load_record(run_dir).py
    assert len(records) == 1
    rec = next(iter(records.values()))
    assert rec.argv[-1].endswith("job.py")
    assert os.path.normpath(rec.exe) == os.path.normpath(sys.executable)
    assert rec.interval == 0.01 and rec.forked_from is None
    assert len(rec.samples) >= 5
    busy = [s for s in rec.samples if funcs(s)[:3] == ["inner", "outer", "<module>"]]
    assert busy, [funcs(s) for s in rec.samples]
    frame = busy[0].threads[next(iter(busy[0].threads))][0]
    assert frame.file == str(tmp_path / "job.py") and frame.line in (6, 7)
    assert list(rec.names.values()) == ["MainThread"]  # the sampler leaves itself out
    assert rec.exit_t is not None  # the interpreter reached its normal exit
    assert done.stdout == "" and done.stderr == ""


def test_sigkill_leaves_the_last_stack_on_disk(tmp_path):
    script = tmp_path / "job.py"
    script.write_text(SPIN)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    proc = subprocess.Popen(
        [sys.executable, str(script)], env=hook_env(run_dir), stdout=subprocess.PIPE, text=True
    )
    try:
        assert proc.stdout.readline().strip() == "ready"
        wait_for(lambda: len(load_record(run_dir).py.get(proc.pid, ()).__dict__["samples"]) > 3)
    finally:
        killed_at = time.time()
        proc.kill()
        proc.wait()
    rec = load_record(run_dir).py[proc.pid]
    assert rec.exit_t is None  # no normal exit was reached
    last = rec.last
    assert "spin" in funcs(last)[:2] and funcs(last)[-2:] == ["main", "<module>"]
    assert killed_at - last.t < 1.0


def test_the_record_says_when_the_process_started_in_ticks_of_the_kernel(tmp_path):
    # `whykilled why` tells by it whether a process of the job runs on. The clock can be set
    # in between, which makes any other time of the start useless for that.
    source = """
import os

def start():
    if not os.path.exists("/proc/self/stat"):
        return None  # as on macOS
    with open("/proc/self/stat", "rb") as file:
        return int(file.read().rpartition(b")")[2].split()[19])

for _ in range(2):
    pid = os.fork()
    if not pid:
        os.closerange(0, 1)  # the lowest free number is that of stdin then
    print(os.getpid(), start(), flush=True)
    if pid:
        os.waitpid(pid, 0)
"""
    done, run_dir = run_script(tmp_path, source)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    told = dict(line.split() for line in done.stdout.splitlines())
    records = load_record(run_dir).py
    assert len(told) == 4 and {str(pid): str(rec.start) for pid, rec in records.items()} == told


def test_stack_ring_stays_small_however_long_the_job_runs(tmp_path):
    source = """
import json, os, time

def dive(n):
    if n:
        return dive(n - 1)
    deadline = time.time() + 0.004
    while time.time() < deadline:
        pass

def times_round():
    # How often the ring of this process has started a new segment so far.
    best = 0
    for index in (0, 1):
        name = "py-%d.%d" % (os.getpid(), index)
        try:
            with open(os.path.join(os.environ["WHYKILLED_RUN_DIR"], name)) as fh:
                best = max(best, json.loads(fh.readline()[2:])["seq"])
        except (OSError, ValueError, KeyError):
            pass
    return best

end = time.time() + 60
i = 0
while time.time() < end:
    i += 1
    dive(i % 40)
    if i % 20 == 0 and times_round() >= 4:
        break
"""
    done, run_dir = run_script(
        tmp_path, source, WHYKILLED_STACK_INTERVAL="0.002", WHYKILLED_STACK_BYTES="4096"
    )
    assert done.returncode == 0, done.stderr
    files = sorted(run_dir.glob("py-*"))
    assert len(files) == 2
    assert all(f.stat().st_size < 4096 + 4096 for f in files)  # a segment plus one write
    seqs = [int(f.read_text().split('"seq": ')[1].split(",")[0]) for f in files]
    assert max(seqs) >= 3  # the ring went round more than once
    rec = next(iter(load_record(run_dir).py.values()))
    assert len(rec.samples) > 10
    stacks = [funcs(s) for s in rec.samples]
    tail = stacks[-10:]
    # Code ids are numbered per segment: every frame still has its name after the ring went
    # round. Only the very last samples, from the exit of the interpreter, can be empty.
    assert not any("?" in names for names in stacks), tail
    # The deep stacks are in the ring as well. The tail alone can fall inside the last file
    # read, which lets the sampler in at every interval on a busy machine.
    assert sum("dive" in names for names in stacks) >= 5, tail


FULL_DISK = """
import itertools, os, time
import _whykilled_hook as hook

write, full, tries = os.write, [], itertools.count(1)

def no_room(data):
    # For the samples taken while the program is in meanwhile(), by the time on the line: one
    # that was taken just before can still be on its way when the program has gone on. That
    # time is rounded to a millisecond.
    last = bytes(data).rstrip(b"\\n").rpartition(b"\\n")[2]
    if not full or last[:2] not in (b"S ", b"= "):
        return False
    taken = float(last.split(b" ")[1])
    return full[0] - 0.001 <= taken and (len(full) == 1 or taken < full[1] + 0.001)

def on_a_full_disk(fd, data):
    if fd < 3 or not no_room(data):
        return write(fd, data)
    room = next(tries) * 7 % 400
    if room < len(data):
        return write(fd, data[:room])  # there is room for a part of it, with any end
    raise OSError(28, "No space left on device")

hook._real.write = on_a_full_disk

def spend(seconds):
    time.sleep(seconds)

def before():
    spend(0.3)

def meanwhile():
    spend(1.5)  # far more than 50 samples

def after():
    spend(0.3)
    os.kill(os.getpid(), 9)

before()
full.append(time.time())
meanwhile()
full.append(time.time())
after()
"""


def test_sampling_goes_on_when_the_disk_has_room_again(tmp_path):
    done, run_dir = run_script(tmp_path, FULL_DISK)
    assert done.returncode == -signal.SIGKILL and done.stderr == ""
    ((_, rec),) = load_record(run_dir).py.items()
    assert any(b"\0\n" in path.read_bytes() for path in run_dir.glob("py-*"))
    samples = rec.samples
    job = str(tmp_path / "job.py")
    while not samples[0].threads or next(iter(samples[0].threads.values()))[-1].file != job:
        samples.pop(0)  # from before the first line of the program
    stacks = [tuple(funcs(sample)) for sample in samples]
    assert stacks[-1] == ("spend", "after", "<module>")
    # Nothing that was written in part is taken for a stack, or for the time of one.
    whole = {("spend", when, "<module>") for when in ("before", "after")}
    assert set(stacks) - {("<module>",), ("before", "<module>"), ("after", "<module>")} == whole
    times = [sample.t for sample in samples]
    assert times == sorted(times) and rec.started - 0.001 <= times[0] and times[-1] < time.time()


def test_an_existing_sitecustomize_still_runs(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import builtins\nbuiltins.THEIRS = __file__\n")
    source = """
import builtins, sys
print(builtins.THEIRS)
print(sys.modules["sitecustomize"].__file__)
print(any(p.endswith("_hook") for p in sys.path))
print(len(sys.modules["_whykilled_hook"]._STATE["sampler"].threads))
"""
    done, _ = run_script(tmp_path, source, PYTHONPATH=os.pathsep.join([HOOK_DIR, str(site)]))
    assert done.returncode == 0, done.stderr
    theirs, loaded, on_path, sampling = done.stdout.splitlines()
    assert theirs == loaded == str(site / "sitecustomize.py")
    assert on_path == "False"
    assert sampling == "1"


def test_a_broken_sitecustomize_fails_the_same_way_as_without_the_hook(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import module_that_does_not_exist\n")
    done, run_dir = run_script(
        tmp_path, "print('still running')", PYTHONPATH=os.pathsep.join([HOOK_DIR, str(site)])
    )
    # Python reports a failing sitecustomize and carries on; the hook must not hide that.
    assert "module_that_does_not_exist" in done.stderr
    assert done.stdout.strip() == "still running"
    assert list(run_dir.glob("py-*"))  # and the sampler started all the same


def test_forked_children_get_their_own_record_and_fork_stays_quiet(tmp_path):
    source = (
        STACKS
        + """
def child_work():
    compute_until(stacks() + 2)

pid = os.fork()
if pid == 0:
    child_work()
    os._exit(0)
os.waitpid(pid, 0)
compute_until(stacks() + 2)
print(os.getpid(), pid)
"""
    )
    # -W always shows Python 3.12's "fork in a multi-threaded process" warning every time.
    # (-W error does not help: the interpreter clears that warning when it is an error.)
    done, run_dir = run_script(tmp_path, source, flags=("-W", "always"))
    assert done.returncode == 0, done.stderr
    assert done.stderr == ""
    parent, child = (int(word) for word in done.stdout.split())
    records = load_record(run_dir).py
    assert set(records) == {parent, child}
    assert records[child].forked_from == parent and records[parent].forked_from is None
    assert any("child_work" in funcs(s) for s in records[child].samples)
    after_fork = [s for s in records[parent].samples if s.t > records[child].started]
    assert after_fork  # the parent's sampler came back after the fork


MANY_FORKS = """
import os, sys, time

deadline = time.time() + 0.3
while time.time() < deadline:  # long enough for the sampler thread to be running
    pass
for _ in range(int(sys.argv[1])):
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
print("forked")
"""


def test_many_forks_in_a_row_stay_quiet(tmp_path):
    # Python 3.12 counts threads before the hook's fork handlers have let the sampler's
    # thread end, and 3.13 counts them after the handler that starts it again. Either way
    # the job sees a warning that its own code did not cause. Rare on 3.12, so fork often.
    # On a busy machine each of them can take a tenth of a second.
    done, run_dir = run_script(tmp_path, MANY_FORKS, "300", flags=("-W", "always"), timeout=600)
    assert done.returncode == 0 and done.stdout == "forked\n", done.stderr
    # A fork waits for the thread for a limited time. On a Mac with more work than it can do,
    # a thread that has ended may be counted for longer (one fork in 300 at a load of 54).
    stray = 3 if sys.platform == "darwin" else 0
    assert done.stderr.count("is multi-threaded") <= stray, done.stderr
    assert list(run_dir.glob("py-*"))  # the sampler did run


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the kernel of Linux")
def test_many_forks_stay_quiet_on_a_busy_machine_too(tmp_path):
    # The kernel counts a thread for a moment after join() has returned. With more to run
    # than processors, a third of the forks of Python 3.15 came in that moment.
    spin = [sys.executable, "-S", "-c", "while True: pass"]
    others = [subprocess.Popen(spin) for _ in range(3 * (os.cpu_count() or 1))]
    try:
        flags = ("-W", "always")
        done, _ = run_script(tmp_path, MANY_FORKS, "300", flags=flags, timeout=600)
    finally:
        for process in others:
            process.kill()
        for process in others:
            process.wait()
    assert done.returncode == 0 and done.stdout == "forked\n", done.stderr
    assert done.stderr.count("is multi-threaded") == 0, done.stderr


FORKS_AT_A_BAD_TIME = """
import os, sys, threading, time
import _whykilled_hook as hook

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

sampler, inside, pauses = hook._STATE["sampler"], threading.Event(), [1.5]
take = sampler.sample

def slow_sample(lag=0.0):
    lines = take(lag)
    inside.set()
    time.sleep(pauses.pop() if pauses else 0.0)
    return lines
"""


def test_a_fork_waits_for_a_sampler_that_is_slow_to_stop(tmp_path):
    # With far more to run than processors, a new thread took two seconds before it ran at
    # all. A fork gave up on it after one, and Python 3.12 warned about two threads.
    source = f"""{FORKS_AT_A_BAD_TIME}
sampler.sample = slow_sample
assert inside.wait(30)
fork()
inside.clear()
print(inside.wait(30))  # and the samples go on
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "always"), timeout=120)
    assert (done.returncode, done.stdout, done.stderr) == (0, "True\n", "")


def test_only_one_fork_waits_long_for_a_sampler_that_is_stuck(tmp_path):
    source = f"""{FORKS_AT_A_BAD_TIME}
waits, [thread] = [], sampler.threads
thread.join = waits.append  # it has not ended after that time
fork()
fork()
print(waits)
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"), timeout=120)
    # Each fork waits before, and looks again after that whether it can start a new one.
    assert (done.returncode, done.stdout) == (0, "[10.0, 0.5, 0.5, 0.5]\n"), done.stderr


@pytest.mark.skipif(
    not sys.platform.startswith("linux") or sys.version_info < (3, 12),
    reason="Python 3.12 and later count the threads that the kernel knows",
)
def test_the_hook_waits_until_the_kernel_has_dropped_a_thread(tmp_path):
    source = """
import threading, time
import _whykilled_hook as hook

thread = threading.Thread(target=time.sleep, args=(0.3,))
thread.start()
started = time.monotonic()
hook._wait_gone(thread.native_id)
print(thread.is_alive(), time.monotonic() - started >= 0.2)
"""
    done, _ = run_script(tmp_path, source)
    assert done.returncode == 0 and done.stdout == "False True\n", (done.stdout, done.stderr)


COUNTS_SAMPLERS = """
import os, signal, sys, threading, time
import _whykilled_hook as hook

def samplers():
    count = 0
    for frame in sys._current_frames().values():
        while frame.f_back is not None:
            frame = frame.f_back
        count += frame.f_globals is vars(hook)
    return count
"""

INTERRUPTED_FORK = (
    COUNTS_SAMPLERS
    + """
parent = os.getpid()
where = sys.argv[1]
owner, name = {
    "before": (hook._Thread, "join"),  # while the sampler's thread ends
    "starting": (hook._Thread, "start"),  # when there is no next one yet
    "started": (hook._Thread, "start"),  # when there is
    "child": (hook._Sampler, "open_files"),
}[where]
real = getattr(owner, name)

def interrupted(self, *args):
    answer = real(self, *args) if where == "started" else None
    if (os.getpid() == parent) == (where != "child"):
        setattr(owner, name, real)
        os.kill(os.getpid(), signal.SIGALRM)  # the signal comes in the midst of the hook
    return answer if where == "started" else real(self, *args)

class Timeout(Exception):
    pass

def handler(signum, frame):
    if sys.argv[2:] == ["deletes its arguments"]:
        del signum, frame  # unused, as some style guides have it
    raise Timeout

signal.signal(signal.SIGALRM, handler)
setattr(owner, name, interrupted)
try:
    pid = os.fork()
except Timeout:
    print("raised in the", "parent" if os.getpid() == parent else "child", flush=True)
    pid = None if os.getpid() == parent else 0
if pid == 0:
    os._exit(0)
setattr(owner, name, real)
try:
    while True:
        os.wait()
except ChildProcessError:
    pass
print("samplers:", samplers())
join, ended = hook._Thread.join, []

def patient(self, timeout):  # a machine with too much to do is slow, a stuck thread never ends
    ended.append(join(self, 30.0))
    return ended[-1]

hook._Thread.join = patient
pid = os.fork()  # everything works as before afterwards
if pid == 0:
    os._exit(0)
os.waitpid(pid, 0)
print("the sampler stopped for the next fork:", ended)
end = time.monotonic() + 0.5
while time.monotonic() < end:
    sum(range(1000))
print("samplers:", samplers())
"""
)


@pytest.mark.parametrize(
    "where, handler",
    [
        ("before", "plain"),
        ("starting", "plain"),
        ("started", "plain"),
        ("child", "plain"),
        # For a while the hook told a handler by the frame that it is passed, and dropped what
        # one raised that had deleted its arguments. The parent's sampler had no thread then.
        ("starting", "deletes its arguments"),
        ("child", "deletes its arguments"),
    ],
)
def test_what_a_signal_handler_raises_during_a_fork_reaches_the_program(tmp_path, where, handler):
    done, run_dir = run_script(tmp_path, INTERRUPTED_FORK, where, handler)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    process = "child" if where == "child" else "parent"
    assert done.stdout == (
        f"raised in the {process}\nsamplers: 1\n"
        "the sampler stopped for the next fork: [True]\nsamplers: 1\n"
    )
    parent = min(load_record(run_dir).py.values(), key=lambda rec: rec.started)
    assert parent.exit_t - parent.samples[-1].t < 0.4


FORKS_WITH_TIMEOUTS = """
import os, signal, time

class Timeout(Exception):
    pass

def handler(signum, frame):
    raise Timeout

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

def seconds():
    started = time.monotonic()
    fork()
    return time.monotonic() - started

signal.signal(signal.SIGALRM, handler)
for n in range(80):
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.0002 + n % 20 * 0.0002)
        while True:
            fork()
    except (Timeout, ChildProcessError):
        pass
    try:
        while True:
            os.wait()
    except ChildProcessError:
        pass
print(min(seconds() for _ in range(3)))
"""


def test_a_timeout_between_two_steps_after_a_fork_does_not_end_the_sampling(tmp_path):
    # It came when the fork was done and the sampler not started yet, and there were no more
    # stacks until the next fork.
    source = (
        COUNTS_SAMPLERS
        + """
class Timeout(Exception):
    pass

def handler(signum, frame):
    raise Timeout

def interrupted():
    hook._real.getpid = getpid
    os.kill(getpid(), signal.SIGALRM)
    return getpid()

signal.signal(signal.SIGALRM, handler)
getpid, parent = os.getpid, os.getpid()
hook._real.getpid = interrupted  # the hook asks for it after the fork
try:
    os.fork()
except Timeout:
    if getpid() != parent:
        os._exit(0)
    print("raised")
os.wait()
print("samplers:", samplers())
"""
    )
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stdout, done.stderr) == (0, "raised\nsamplers: 1\n", "")


CHILD_INTERRUPTED = (
    COUNTS_SAMPLERS
    + """
parent = os.getpid()
owner, name = {
    "making": (hook._Sampler, "__init__"),  # the sampler of the parent is gone already
    "opening": (hook._Sampler, "open_files"),
    "starting": (hook._Thread, "start"),  # the sampler is there, its thread is not
    "crashes": (hook, "_fault_setup"),  # it samples, and faulthandler writes elsewhere
}[sys.argv[1]]
real = getattr(owner, name)

def interrupted(*args, **kwargs):
    if os.getpid() != parent:
        setattr(owner, name, real)
        os.kill(os.getpid(), signal.SIGALRM)  # the signal comes in the midst of the hook
    return real(*args, **kwargs)

class Timeout(Exception):
    pass

def handler(signum, frame):
    if sys.argv[2:] == ["deletes its arguments"]:
        del signum, frame  # unused, as some style guides have it
    raise Timeout

signal.signal(signal.SIGALRM, handler)
setattr(owner, name, interrupted)
try:
    pid = os.fork()
except Timeout:
    pid = 0
    print("raised in the child", flush=True)
if pid == 0:
    path = os.path.join(os.environ["WHYKILLED_RUN_DIR"], "py-%d.0" % os.getpid())

    def sampled():
        try:
            with open(path, "rb") as file:
                return sum(line[:2] in (b"S ", b"= ") for line in file)
        except OSError:
            return 0

    end = time.monotonic() + 5.0  # slow machines hand the sampler its turn late
    while sampled() < 3 and time.monotonic() < end:
        for _ in range(100):
            sum(range(1000))
    sampler = hook._STATE["sampler"]
    print("child:", samplers(), sampler.pid == os.getpid(), sampler.steps_left, flush=True)
    os._exit(0)
setattr(owner, name, real)
os.waitpid(pid, 0)
print("parent:", samplers())
"""
)


@pytest.mark.parametrize("where", ["making", "opening", "starting", "crashes"])
def test_a_child_is_sampled_although_a_signal_handler_raised_as_it_began(tmp_path, where):
    # The hook did its work after the fork once more, but went on only when it had stopped
    # before the sampler of the parent was dropped.
    done, run_dir = run_script(tmp_path, CHILD_INTERRUPTED, where, flags=("-W", "ignore"))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "raised in the child\nchild: 1 True 0\nparent: 1\n"
    records = load_record(run_dir).py.values()
    child = next(rec for rec in records if rec.forked_from is not None)
    assert len(child.samples) >= 3


def test_what_a_handler_raises_is_the_program_s_although_it_deleted_its_arguments(tmp_path):
    # For a while the hook told a handler apart by the frame that it is passed, and dropped what
    # a handler raised that had deleted its arguments.
    done, _ = run_script(
        tmp_path, CHILD_INTERRUPTED, "opening", "deletes its arguments", flags=("-W", "ignore")
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "raised in the child\nchild: 1 True 0\nparent: 1\n"


TIMEOUT_IN_THE_HOOK = (
    COUNTS_SAMPLERS
    + """
import functools, itertools, types

def handler(signum, frame):
    raise TimeoutError("the program's own time limit")

signal.signal(signal.SIGALRM, handler)
name = sys.argv[1]
real = getattr(os, name)
if name == "getppid":
    # C code only: the handler runs in a frame of the hook.
    once = itertools.chain(
        map(signal.raise_signal, [signal.SIGALRM]),
        itertools.starmap(real, itertools.repeat(())),
    )
    stand_in = functools.partial(next, once)
else:
    def make(real, getpid, parent, raise_signal, signum):
        fired = []

        def call(*args, **more):
            if getpid() != parent and not fired:
                fired.append(True)
                raise_signal(signum)
            return real(*args, **more)

        return call

    call = make(real, os.getpid, os.getpid(), signal.raise_signal, signal.SIGALRM)
    # With a frame of the hook, too: the real function is C code, which has none.
    stand_in = types.FunctionType(call.__code__, vars(hook), name, None, call.__closure__)
setattr(hook._real, name, stand_in)
try:
    pid, raised = os.fork(), None
except TimeoutError as exc:
    pid, raised = 0, exc
setattr(hook._real, name, real)
if pid == 0:
    print("child:", repr(raised), samplers(), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
print("parent:", samplers())
"""
)


@pytest.mark.parametrize(
    "name",
    [
        "getppid",  # as the first segment of the child begins
        "fstat",  # as the files of the parent are closed
        "stat",  # as the child looks whether the run is over
    ],
)
def test_a_timeout_error_of_a_handler_in_the_midst_of_the_hook_is_the_program_s(tmp_path, name):
    # TimeoutError is an OSError, and the hook took it for an error of its own files.
    done, _ = run_script(
        tmp_path,
        TIMEOUT_IN_THE_HOOK,
        name,
        flags=("-W", "ignore"),
        WHYKILLED_STACK_BYTES="10000000",  # no segment begins in the parent
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == 'child: TimeoutError("the program\'s own time limit") 1\nparent: 1\n'


@pytest.mark.parametrize("where", ["sysconf", "close"])
def test_a_handler_that_raises_as_the_files_of_a_child_are_opened_leaves_none_open(tmp_path, where):
    # The descriptor that os.open() had given the hook was left open when a signal handler
    # raised while the hook moved the file to a high number (as it asked for the highest
    # number), or as it closed the first descriptor after that.
    source = (
        COUNTS_SAMPLERS
        + """
import functools, itertools

class Timeout(Exception):
    pass

def handler(signum, frame):
    raise Timeout

signal.signal(signal.SIGALRM, handler)
parent, real_sysconf, real_close, armed = os.getpid(), os.sysconf, os.close, [True]
if sys.argv[1] == "sysconf":
    # C code only, which the hook calls as it opens the first file of the child.
    once = itertools.chain(
        map(signal.raise_signal, [signal.SIGALRM]),
        itertools.starmap(real_sysconf, itertools.repeat(("SC_OPEN_MAX",))),
    )
    hook._real.sysconf = functools.partial(next, once)
else:
    def close(fd):
        if armed[0] and fd < 100 and os.getpid() != parent:  # not one of the parent's files
            armed[0] = False
            signal.raise_signal(signal.SIGALRM)
        return real_close(fd)

    hook._real.close = close
try:
    pid, raised = os.fork(), None
except Timeout as exc:
    pid, raised = 0, exc
hook._real.sysconf, hook._real.close = real_sysconf, real_close
if pid == 0:
    run_dir = os.environ["WHYKILLED_RUN_DIR"]
    files = set()
    for which in (0, 1):
        st = os.stat(os.path.join(run_dir, "py-%d.%d" % (os.getpid(), which)))
        files.add((st.st_dev, st.st_ino))
    on_them = 0
    for fd in range(256):
        try:
            st = os.fstat(fd)
        except OSError:
            continue
        on_them += (st.st_dev, st.st_ino) in files
    print("child:", repr(raised), on_them, samplers(), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
print("parent:", samplers())
"""
    )
    done, _ = run_script(
        tmp_path,
        source,
        where,
        flags=("-W", "ignore"),
        WHYKILLED_STACK_BYTES="10000000",  # no segment begins in the parent
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "child: Timeout() 2 1\nparent: 1\n"


def test_a_file_that_is_open_already_keeps_its_descriptor(tmp_path):
    # A program that embeds Python can end the interpreter and start one again. Each left two
    # or three descriptors of the hook open.
    source = """
import os, sys
import _whykilled_hook as hook

path = os.path.join(sys.argv[1], "file")
first = hook._open(path)
print(hook._open(path) == first, hook._open(path + "2") != first)
"""
    done, _ = run_script(tmp_path, source, str(tmp_path), WHYKILLED_STACK_INTERVAL="1000")
    assert (done.returncode, done.stdout, done.stderr) == (0, "True True\n", ""), done.stderr


CRASH_FILE_INTERRUPTED = (
    COUNTS_SAMPLERS
    + """
import faulthandler

class Timeout(Exception):
    pass

def handler(signum, frame):
    raise Timeout

when, parent, real = sys.argv[1], os.getpid(), faulthandler.enable

def enable(*args, **kwargs):
    if os.getpid() != parent and faulthandler.enable is enable:
        faulthandler.enable = real
        if when == "before":
            signal.raise_signal(signal.SIGALRM)
        real(*args, **kwargs)
        signal.raise_signal(signal.SIGALRM)
    return real(*args, **kwargs)

signal.signal(signal.SIGALRM, handler)
faulthandler.enable = enable
try:
    pid, raised = os.fork(), None
except Timeout as exc:
    pid, raised = 0, exc
if pid == 0:
    file = hook._STATE["fault"][1]
    path = os.path.join(os.environ["WHYKILLED_RUN_DIR"], "fault-%d.txt" % os.getpid())
    st = os.stat(path)
    same = file[1:] == (st.st_dev, st.st_ino)
    print("child:", repr(raised), hook._owned(*file), same, flush=True)
    os._exit(0)
os.waitpid(pid, 0)
"""
)


@pytest.mark.parametrize("when", ["before", "after"])
def test_the_crash_file_of_a_child_stays_open_although_a_handler_raised(tmp_path, when):
    # The second try to set it up took over the descriptor of the first one, and then closed
    # that for being the old one.
    done, _ = run_script(
        tmp_path,
        CRASH_FILE_INTERRUPTED,
        when,
        flags=("-W", "ignore"),
        WHYKILLED_FAULTHANDLER="1",
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "child: Timeout() True True\n"


def test_a_child_whose_files_cannot_be_opened_is_not_sampled(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root writes whatever the permission bits")
    source = """
import os, sys, time
import _whykilled_hook as hook

run_dir = os.environ["WHYKILLED_RUN_DIR"]
os.chmod(run_dir, 0o500)
pid = os.fork()
if pid == 0:
    grandchild = os.fork()  # the sampler of the child would start here
    if grandchild == 0:
        os._exit(0)
    os.waitpid(grandchild, 0)
    print("child:", hook._STATE["sampler"], len(sys._current_frames()), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
os.chmod(run_dir, 0o700)
print("parent:", hook._STATE["sampler"].pid == os.getpid())
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stdout, done.stderr) == (0, "child: None 1\nparent: True\n", "")


def test_no_thread_of_the_parent_stays_in_a_fork_in_the_child_of_c_code(tmp_path):
    # Another thread was in a wrapped fork when C code forked. In the child, a new thread with
    # its id, as Linux hands out, would have looked as if it were in a fork as well.
    source = """
import os, threading
import _whykilled_hook as hook

real = os.fork.__wrapped__
inside, go_on = threading.Event(), threading.Event()

def slow():
    inside.set()
    go_on.wait()
    return real()

def slow_fork():
    pid = hook._wrap_fork(slow)()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

thread = threading.Thread(target=slow_fork)
thread.start()
inside.wait()
pid = real()  # past the wrapper, as C code forks
if pid == 0:
    print("child:", len(hook._WRAPPED), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
print("parent:", len(hook._WRAPPED), flush=True)
go_on.set()
thread.join()
print("then:", len(hook._WRAPPED))
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stdout, done.stderr) == (0, "child: 0\nparent: 1\nthen: 0\n", "")


SEGMENT_WITHOUT_ROOM = """
import errno, os, time
import _whykilled_hook as hook

write, failed = os.write, []

def on_a_full_disk(fd, data):
    if not failed and bytes(data[:3]) == b"H {":  # the start of the next segment
        failed.append(time.time())
        raise OSError(errno.ENOSPC, "No space left on device")
    return write(fd, data)

def deep(n):
    return deep(n - 1) if n else sum(range(1000))

hook._real.write = on_a_full_disk
end = time.monotonic() + 40.0
while not failed and time.monotonic() < end:
    deep(30)
time.sleep(0.2)  # one stack all the time: short lines, so no further segment begins
print(failed[0])
"""


def test_a_segment_whose_start_found_no_room_keeps_the_mark_of_it(tmp_path):
    # The hook begins the segment anew in the same file, and that dropped the mark.
    done, run_dir = run_script(tmp_path, SEGMENT_WITHOUT_ROOM, WHYKILLED_STACK_BYTES="4096")
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    failed = float(done.stdout)
    (rec,) = load_record(run_dir).py.values()
    before = max(sample.t for sample in rec.samples if sample.t <= failed)
    after = min(sample.t for sample in rec.samples if sample.t > failed)
    assert any((a is None or a < after) and b > before for a, b in rec.no_room), rec.no_room


EXIT_AFTER_A_FULL_DISK = """
import errno, os, time
import _whykilled_hook as hook

write, state = os.write, {"armed": True, "failing": False}

def on_a_full_disk(fd, data):
    if state["armed"] and bytes(data[:3]) == b"H {":  # the disk fills as a segment begins
        state["armed"], state["failing"] = False, True
    if state["failing"]:
        raise OSError(errno.ENOSPC, "No space left on device")
    return write(fd, data)

def deep(n):
    return deep(n - 1) if n else sum(range(1000))

hook._real.write = on_a_full_disk
end = time.monotonic() + 40.0
while not state["failing"] and time.monotonic() < end:
    deep(30)
began = time.monotonic()
while time.monotonic() < began + 0.3:
    deep(30)
print(state["failing"])
state["failing"] = False  # the program frees room as it ends
"""


def test_the_first_line_that_gets_in_after_a_segment_found_no_room_stays(tmp_path):
    # The hook began the segment anew in the same file once a line had got in, and emptied the
    # file. The exit mark was lost when it was that line. The start is tried before a line now.
    done, run_dir = run_script(
        tmp_path,
        EXIT_AFTER_A_FULL_DISK,
        WHYKILLED_STACK_BYTES="4096",
        WHYKILLED_STACK_INTERVAL="0.01",
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "True\n", ""), done.stderr
    (newest,) = [path.read_bytes().split(b"\n") for path in run_dir.glob("py-*.1")]
    assert newest[0] == b"\0" and newest[1].startswith(b"H {"), newest
    assert [line[:2] for line in newest[2:] if line[:2] == b"X "] == [b"X "], newest
    (rec,) = load_record(run_dir).py.values()
    assert rec.exit_t is not None and rec.samples and rec.exit_t >= rec.samples[-1].t
    # The mark is placed between the last line in the other file and the start in this one.
    ((after, then),) = rec.no_room
    assert after == max(sample.t for sample in rec.samples if sample.t < then)
    assert after < then <= rec.exit_t


def test_a_long_command_line_leaves_room_for_the_stacks(tmp_path):
    # The start of a segment has the command line. One longer than the segment made each line
    # begin a new segment, and the one that the exit mark began emptied the last samples.
    source = """
import time

end = time.monotonic() + 0.5
while time.monotonic() < end:
    sum(range(1000))
"""
    long_argument = "x" * 70_000  # more than a segment, 64 KiB
    done, run_dir = run_script(tmp_path, source, long_argument, WHYKILLED_STACK_INTERVAL="0.01")
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    (rec,) = load_record(run_dir).py.values()
    assert rec.samples and rec.exit_t - rec.samples[-1].t < 0.3
    starts = [
        path.read_bytes().count(b"\nH {") + 1
        for path in run_dir.glob("py-*")
        if path.stat().st_size
    ]
    assert starts == [1], starts


def test_no_name_and_no_command_line_makes_the_record_too_long_to_read(tmp_path):
    source = """
import sys, threading, time

long = "\U0001f600" * 2_000_000  # each takes 12 bytes in the record
sys.orig_argv = sys.argv = ["job.py", "first", *["\\x01" * 10_000] * 500]
names = {}
exec(compile("def work():\\n    time.sleep(0.5)", "/srv/" + long, "exec"), {"time": time}, names)
work = names["work"]
work.__code__ = work.__code__.replace(co_name="work" + long)
thread = threading.Thread(target=work, name="busy" + long)
thread.start()
thread.join()
"""
    done, run_dir = run_script(tmp_path, source, WHYKILLED_STACK_BYTES="2000")
    assert (done.returncode, done.stderr) == (0, "")
    (rec,) = load_record(run_dir).py.values()
    assert rec.argv[:2] == ["job.py", "first"] and rec.argv[-1] == "..." and 20 < len(rec.argv) < 30
    ((tid, name),) = [item for item in rec.names.items() if item[1] != "MainThread"]
    ((file, func),) = {(f.file, f.func) for s in rec.samples for f in s.threads.get(tid, ())[:1]}
    for text, start in ((name, "busy"), (file, "/srv/"), (func, "work")):
        assert text.startswith(start + "\U0001f600") and len(text) == 4096
    assert max(path.stat().st_size for path in run_dir.iterdir()) < 4 << 20


def test_a_start_that_finds_no_room_is_not_made_anew_at_each_try(tmp_path):
    # Its command line, written out as JSON text, took milliseconds when it was long, and a
    # start that finds no room is tried again at each sample.
    source = """
import errno, os, time
import _whykilled_hook as hook

real_json, write = hook._json, os.write
state = {"full": False, "made": 0, "tries": 0}

def counted(value):
    if state["full"] and isinstance(value, dict) and "argv" in value:
        state["made"] += 1
    return real_json(value)

def on_a_full_disk(fd, data):
    start = fd > 2 and bytes(data).lstrip(b"\\0\\n")[:3] == b"H {"
    state["full"] = state["full"] or start  # it fills as the next segment begins
    if fd > 2 and state["full"]:
        state["tries"] += start
        raise OSError(errno.ENOSPC, "No space left on device")
    return write(fd, data)

def deep(n):
    return deep(n - 1) if n else time.sleep(0.001)

hook._json, hook._real.write = counted, on_a_full_disk
end = time.monotonic() + 30.0
while state["tries"] < 5 and time.monotonic() < end:
    deep(20 + int(time.monotonic() * 100) % 10)  # the stacks change
print(state["tries"] >= 5, state["made"])
"""
    done, _ = run_script(
        tmp_path, source, WHYKILLED_STACK_BYTES="4096", WHYKILLED_STACK_INTERVAL="0.01"
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "True 0\n", ""), done.stderr


LITTLE_ROOM_AT_A_TIME = """
import errno, os, time
import _whykilled_hook as hook

sampler = hook._STATE["sampler"]
write, ftruncate, fstat = os.write, os.ftruncate, os.fstat
disk = {"on": True, "free": 0}  # for the stack files, which have filled it

def stack_file(fd):
    return fd in [file[0] for file in sampler.files]

def on_a_full_disk(fd, data):
    if not (disk["on"] and stack_file(fd)):
        return write(fd, data)
    if not disk["free"]:
        raise OSError(errno.ENOSPC, "No space left on device")
    done = write(fd, bytes(data[: disk["free"]]))  # as far as there is room
    disk["free"] -= done
    return done

def truncated(fd, length):
    before = fstat(fd).st_size
    ftruncate(fd, length)
    if disk["on"] and stack_file(fd):
        disk["free"] += max(0, before - length)

def deep(n):  # it sleeps: on macOS runners, a sampler that waits for the GIL took over 10 s
    return deep(n - 1) if n else time.sleep(0.001)

hook._real.write, hook._real.ftruncate = on_a_full_disk, truncated
began = time.monotonic()
step = 0
while sampler.seq < 4 and time.monotonic() < began + 30.0:
    step += 1
    while time.monotonic() < began + 0.1 * step:  # the stacks change
        deep(20 + int(time.monotonic() * 100) % 10)
    disk["free"] = 4096  # it deletes a small file, and writes into what the hook leaves
disk["on"] = False
print(sampler.seq >= 4)
"""


def test_a_segment_start_that_needs_more_room_than_is_freed_at_a_time_gets_in(tmp_path):
    # A try of the start kept what the try before had got in. One larger than the room that the
    # program freed at a time never got in, and the file grew by each try.
    long_argument = "x" * 5000  # the start has the command line
    done, run_dir = run_script(
        tmp_path,
        LITTLE_ROOM_AT_A_TIME,
        long_argument,
        WHYKILLED_STACK_BYTES="8192",
        WHYKILLED_STACK_INTERVAL="0.01",
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "True\n", ""), done.stderr
    files = [path.read_bytes() for path in run_dir.glob("py-*")]
    limit = len(long_argument) + 8192 + 4096  # the start, the lines of a segment, one write
    assert all(len(data) < limit for data in files), [len(data) for data in files]
    for data in files:
        start = data.lstrip(b"\0\n").split(b"\n", 1)[0]
        assert start.startswith(b"H {") and start.endswith(b"}") and b"\0" not in start
        assert data.count(b"H {") == 1
    (rec,) = load_record(run_dir).py.values()
    assert rec.exit_t is not None and rec.samples


STARTED_TWICE = (
    COUNTS_SAMPLERS
    + """
parent = os.getpid()
real_write = os.write

def write(fd, data):
    done = real_write(fd, data)
    if os.getpid() != parent and bytes(data[:3]) == b"H {":
        hook._real.write = real_write
        os.kill(os.getpid(), signal.SIGALRM)  # the header is whole when the handler raises
    return done

class Timeout(Exception):
    pass

def handler(signum, frame):
    raise Timeout

signal.signal(signal.SIGALRM, handler)
hook._real.write = write
try:
    pid = os.fork()
except Timeout:
    pid = 0
    print("raised in the child", flush=True)
if pid == 0:
    path = os.path.join(os.environ["WHYKILLED_RUN_DIR"], "py-%d.0" % os.getpid())

    def sampled():
        try:
            with open(path, "rb") as file:
                return sum(line[:2] in (b"S ", b"= ") for line in file)
        except OSError:
            return 0

    end = time.monotonic() + 5.0
    while sampled() < 3 and time.monotonic() < end:
        for _ in range(100):
            sum(range(1000))
    print("child:", samplers(), flush=True)
    os._exit(0)
hook._real.write = real_write
os.waitpid(pid, 0)
print("parent:", samplers())
"""
)


def test_a_child_whose_start_was_interrupted_has_no_mark_of_a_failed_write(tmp_path):
    # The second start of the child took over the mark that a write leaves while it is under
    # way, although the files had been emptied, and the report put the gap down to the disk.
    done, run_dir = run_script(tmp_path, STARTED_TWICE, flags=("-W", "ignore"))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "raised in the child\nchild: 1\nparent: 1\n"
    child = next(rec for rec in load_record(run_dir).py.values() if rec.forked_from is not None)
    assert len(child.samples) >= 3 and child.no_room == []
    data = b"".join(path.read_bytes() for path in run_dir.glob(f"py-{child.pid}.*"))
    assert b"\0" not in data


PUTS_ITS_OWN_IN_THEIR_PLACE = """
import gc, os, sys, time

calls, real = [], {}

def replace(module, name):
    real[name] = getattr(module, name)

    def stand_in(*args, **kwargs):
        calls.append(name)
        raise RuntimeError("the program's own " + name)

    setattr(module, name, stand_in)

names = "access close dup2 fstat ftruncate getpid getppid lseek open stat sysconf write"
for name in names.split():
    replace(os, name)
for name in "monotonic sleep time".split():
    replace(time, name)
for name in "disable enable get_threshold isenabled set_threshold".split():
    replace(gc, name)
replace(sys, "_current_frames")

def work(seconds):
    end = real["monotonic"]() + seconds
    while real["monotonic"]() < end:
        sum(range(1000))

work(0.3)
pid = os.fork()
work(1.5)
if pid == 0:
    os._exit(0)
os.waitpid(pid, 0)
os.closerange(3, 1024)  # the sampler opens its files again, a second later
print(real["time"]())
work(2.0)
print(calls)
"""


def test_what_a_program_puts_in_the_place_of_functions_of_os_is_not_called(tmp_path):
    # eventlet, pyfakefs and freezegun do that. The times in the record were theirs then, and
    # an error of theirs in a child could come out of os.fork() there.
    done, run_dir = run_script(tmp_path, PUTS_ITS_OWN_IN_THEIR_PLACE, flags=("-W", "ignore"))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    closed, calls = done.stdout.splitlines()
    assert calls == "[]"
    records = load_record(run_dir).py.values()
    (child,) = [rec for rec in records if rec.forked_from is not None]
    (parent,) = [rec for rec in records if rec.forked_from is None]
    assert len(child.samples) >= 3 and len(parent.samples) >= 10
    assert parent.samples[-1].t > float(closed) + 1.0 and parent.exit_t is not None


def test_forks_stay_quick_after_timeouts_that_came_in_the_midst_of_some(tmp_path):
    # One that came between two steps of the hook left a lock locked, and every later fork
    # waited 1.5 s for it.
    done, _ = run_script(tmp_path, FORKS_WITH_TIMEOUTS, flags=("-W", "ignore"))
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert float(done.stdout) < 0.5


def test_a_lock_is_never_left_locked_by_a_signal_handler(tmp_path):
    source = """
import _thread, signal, time
import _whykilled_hook as hook

class Timeout(Exception):
    pass

def handler(signum, frame):
    raise Timeout

lock = _thread.allocate_lock()
assert hook._passed(lock, 0.1) and not lock.locked()
lock.acquire()
assert not hook._passed(lock, 0.1) and lock.locked()
lock.release()
signal.signal(signal.SIGALRM, handler)
end, raised = time.monotonic() + 1.0, 0
while time.monotonic() < end:
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.00002 + raised % 50 * 0.000002)
        while True:
            hook._passed(lock, 0.1)
    except Timeout:
        raised += 1
    assert not lock.locked()
print(raised)
"""
    done, _ = run_script(tmp_path, source, WHYKILLED_STACK_INTERVAL="1000")
    assert done.returncode == 0 and int(done.stdout) > 100, (done.stdout, done.stderr)


FORKS_UNTIL_INTERRUPTED = """
import os, subprocess, sys

def os_fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

def subprocess_with_preexec_fn():
    process = subprocess.Popen(["/bin/sh", "-c", ":"], preexec_fn=lambda: None)
    kept.append(process)  # Python drops what is raised in Popen.__del__
    process.wait()

kept = []
print("ready", flush=True)
try:
    while True:
        globals()[sys.argv[1]]()
except KeyboardInterrupt:
    print("interrupted", flush=True)
    os._exit(0)
"""


@pytest.mark.parametrize("step", ["os_fork", "subprocess_with_preexec_fn"])
def test_an_interrupt_is_never_lost_beside_forks(tmp_path, step):
    # At-fork hooks stopped the sampler once. The interpreter drops what is raised in one,
    # and a process that forks all the time lost every second Ctrl-C.
    script = tmp_path / "job.py"
    script.write_text(FORKS_UNTIL_INTERRUPTED)
    (tmp_path / "run").mkdir()
    for attempt in range(15):
        process = subprocess.Popen(
            [sys.executable, "-W", "ignore", str(script), step],
            env=hook_env(tmp_path / "run", WHYKILLED_STACK_INTERVAL="0.1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert process.stdout.readline() == "ready\n"
            time.sleep(0.02 + attempt * 0.004)
            process.send_signal(signal.SIGINT)
            out, err = process.communicate(timeout=20)
        finally:
            process.kill()
        assert (process.returncode, out, err) == (0, "interrupted\n", "")


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older versions do not warn")
def test_a_fork_warning_that_the_program_causes_itself_names_its_own_line(tmp_path):
    source = """
import os, threading

done = threading.Event()
threading.Thread(target=done.wait).start()
pid = os.fork()
if pid == 0:
    os._exit(0)
os.waitpid(pid, 0)
done.set()
"""
    done, _ = run_script(tmp_path, source)  # shown by default: it is the main module's
    job = tmp_path / "job.py"
    plain = subprocess.run([sys.executable, str(job)], capture_output=True, text=True, timeout=60)
    assert f"{job}:6: DeprecationWarning: This process (pid=" in plain.stderr
    assert [line.split("(pid=")[0] for line in done.stderr.splitlines()] == [
        line.split("(pid=")[0] for line in plain.stderr.splitlines()
    ]


TWO_THREADS_FORK = """
import os, threading, time

def forks():
    for _ in range(60):
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)

threads = [threading.Thread(target=forks) for _ in range(2)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()

def alone_again():
    end = time.monotonic() + 0.5
    while time.monotonic() < end:
        sum(range(1000))

alone_again()
if os.path.isdir("/proc/self/task"):
    assert len(os.listdir("/proc/self/task")) == 2  # this one and the sampler's
"""


def test_two_threads_that_fork_at_the_same_time(tmp_path):
    flags = ("-W", "ignore")
    done, run_dir = run_script(
        tmp_path, TWO_THREADS_FORK, flags=flags, timeout=300, WHYKILLED_DEBUG="1"
    )
    assert done.returncode == 0 and done.stderr == "", done.stderr  # no thread was waited for
    parent = min(load_record(run_dir).py.values(), key=lambda rec: rec.started)
    assert any("alone_again" in funcs(sample) for sample in parent.samples)
    assert parent.exit_t - parent.samples[-1].t < 0.5  # it was sampled up to the end


FOUR_THREADS_FORK = (
    COUNTS_SAMPLERS
    + """
sys.setswitchinterval(1e-6)  # so that the threads get in each other's way
end = time.monotonic() + 3.0

def forks():
    while time.monotonic() < end:
        pid = os.fork()
        if pid == 0:
            os._exit(0)
        os.waitpid(pid, 0)

threads = [threading.Thread(target=forks) for _ in range(4)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
time.sleep(0.5)
print(samplers())
"""
)


def test_threads_that_fork_at_the_same_time_leave_one_sampler(tmp_path):
    done, _ = run_script(tmp_path, FOUR_THREADS_FORK, flags=("-W", "ignore"), timeout=300)
    assert done.returncode == 0 and done.stdout == "1\n" and done.stderr == "", done


IN_THE_MIDST_OF_A_FORK = """
import os, sys, threading
import _whykilled_hook as hook

real = os.fork.__wrapped__
inside, go_on = threading.Event(), threading.Event()

def slow():
    inside.set()
    go_on.wait()
    return real()

def wait_for(pid):
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

def slow_fork():
    wait_for(hook._wrap_fork(slow)())
"""


@pytest.mark.skipif(sys.version_info < (3, 12), reason="older versions have no hook before a fork")
def test_no_hook_runs_in_a_fork_while_another_thread_comes_back_from_its_own(tmp_path):
    # What a signal handler of the program raises in such a hook is lost.
    source = (
        IN_THE_MIDST_OF_A_FORK
        + """
def another():
    inside.wait()
    wait_for(os.fork())
    go_on.set()

sampler = hook._STATE["sampler"]
pause, calls = sampler.pause, []

def counted(*args):
    calls.append(threading.current_thread() is threading.main_thread())
    return pause(*args)

sampler.pause = counted
thread = threading.Thread(target=another)
thread.start()
slow_fork()
thread.join()
print(sorted(calls))
"""
    )
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stdout, done.stderr) == (0, "[False, True]\n", "")


def test_a_process_that_c_code_forks_beside_another_fork_is_sampled(tmp_path):
    source = (
        IN_THE_MIDST_OF_A_FORK
        + """
thread = threading.Thread(target=slow_fork)
thread.start()
inside.wait()
pid = real()  # as C code does it, past the function that the hook has put in its place
if pid == 0:
    print(hook._STATE["sampler"].pid == os.getpid(), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
go_on.set()
thread.join()
"""
    )
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stdout, done.stderr) == (0, "True\n", "")


def test_a_fork_with_no_python_function_below_it(tmp_path):
    done, run_dir = run_script(tmp_path, "import atexit, os\natexit.register(os.fork)\n")
    assert done.returncode == 0 and done.stdout == done.stderr == "", done.stderr
    assert wait_for(lambda: len(load_record(run_dir).py) == 2)


def test_a_fork_that_c_code_makes_stays_quiet(tmp_path):
    source = (
        STACKS
        + """
import subprocess, sys

def child_setup():
    os.write(1, b"set up\\n")

end = time.monotonic() + 0.1
while time.monotonic() < end:
    pass
for _ in range(20):
    subprocess.run([sys.executable, "-S", "-c", "pass"], preexec_fn=child_setup, check=True)
print(time.time())
compute_until(stacks() + 2)
"""
    )
    done, run_dir = run_script(tmp_path, source, flags=("-W", "always"), timeout=300)
    assert done.returncode == 0, done.stderr
    *each, after = done.stdout.splitlines()
    assert each == ["set up"] * 20
    stray = 1 if sys.platform == "darwin" else 0  # see test_many_forks_in_a_row_stay_quiet
    assert done.stderr.count("is multi-threaded") <= stray, done.stderr
    parent = min(load_record(run_dir).py.values(), key=lambda rec: rec.started)
    assert parent.samples[-1].t > float(after)  # its stacks go on


@pytest.mark.skipif(not hasattr(os, "unshare"), reason="Python 3.12 and later on Linux have it")
def test_a_process_with_one_thread_may_still_unshare_its_user_namespace(tmp_path):
    source = """
import os

os.unshare(os.CLONE_NEWUSER)
print("done")
"""
    plain = subprocess.run([sys.executable, "-c", source], capture_output=True, text=True)
    if plain.returncode != 0:
        pytest.skip("this system does not allow it: " + plain.stderr.splitlines()[-1])
    done, _ = run_script(tmp_path, source)
    assert (done.returncode, done.stdout, done.stderr) == (0, "done\n", "")


@pytest.mark.skipif(not hasattr(os, "unshare"), reason="Python 3.12 and later on Linux have it")
def test_a_call_that_forks_has_patience_until_the_kernel_has_dropped_the_thread(tmp_path):
    # Where a Python process took ten seconds to start, the kernel still counted the thread
    # after one second. Then unshare(CLONE_NEWUSER) failed, and a fork warned.
    source = """
import os, sys, time

def took(call, seconds, speed=1):
    began = time.monotonic()
    real = sys.modules["_whykilled_hook"]._real
    real.access = lambda path, mode: time.monotonic() - began < seconds  # the thread is there
    real.monotonic = lambda: speed * time.monotonic()
    call()
    return round(time.monotonic() - began, 1)

def unshare():
    try:
        os.unshare(0)
    except PermissionError:
        pass  # a container may forbid the call; it has waited all the same

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

print(took(unshare, 1.6) >= 1.6, took(fork, 1.6) >= 1.6, took(fork, 600, 10) < 60)
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"), timeout=120)
    assert (done.returncode, done.stdout, done.stderr) == (0, "True True True\n", "")


FORKS_ALL_THE_TIME = """
import os, signal, sys, time

def one_process_for_each_item():
    pid = os.fork()
    if pid == 0:
        time.sleep(0.02)
        os._exit(0)
    os.waitpid(pid, 0)

def forks_without_waiting():
    if os.fork() == 0:
        os._exit(0)
    sum(range(20_000))  # less than a thread that wants the interpreter lock waits for it

def main(step, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        step()

if sys.argv[1] == "forks_without_waiting":
    signal.signal(signal.SIGCHLD, signal.SIG_IGN)  # nobody collects them
print(time.time(), flush=True)
main(globals()[sys.argv[1]], 3.0)
"""


@pytest.mark.parametrize("step", ["one_process_for_each_item", "forks_without_waiting"])
def test_a_process_that_forks_all_the_time_is_sampled_too(tmp_path, step):
    # The sampler stops for each fork. When it then waited for a whole interval again, a
    # process that forks more often than that had no stack at all.
    done, run_dir = run_script(
        tmp_path, FORKS_ALL_THE_TIME, step, WHYKILLED_STACK_INTERVAL="0.1", timeout=300
    )
    assert done.returncode == 0, done.stderr
    parent = min(load_record(run_dir).py.values(), key=lambda rec: rec.started)
    began = float(done.stdout)  # the imports before that can take long
    samples = [sample for sample in parent.samples if sample.threads and sample.t > began]
    assert len(samples) >= 5, len(parent.samples)  # 30 were due
    for sample in samples:
        assert funcs(sample)[-2:] == ["main", "<module>"], funcs(sample)
        assert {frame.file for frame in next(iter(sample.threads.values()))} == {
            str(tmp_path / "job.py")
        }, funcs(sample)  # none of the hook's own
    # No native code held the interpreter lock. One can be late on a busy machine.
    assert sorted(sample.lag for sample in samples)[len(samples) // 2] < 0.2


EXIT_DURING_A_SAMPLE = """
import sys, threading, time
import _whykilled_hook as hook

sampler = hook._STATE["sampler"]
inside = threading.Event()
take = sampler.sample

def slow_sample(lag=0.0):
    lines = take(lag)
    inside.set()
    time.sleep(float(sys.argv[1]))  # still sampling when the program ends
    return lines

sampler.sample = slow_sample
assert inside.wait(30)
[thread] = sampler.threads
thread.patience = float(sys.argv[2])
started = time.monotonic()
hook._at_exit()  # what atexit runs, last of all the exit handlers
waited = time.monotonic() - started
print(thread.join(0), round(waited, 2))
"""


def test_the_sampler_has_ended_before_the_interpreter_finalizes(tmp_path):
    # A daemon thread that wakes up while the interpreter finalizes can crash it: Python
    # 3.12.16 on macOS died with SIGSEGV in take_gil that way after `python -c pass`,
    # because the exit handler had just woken the sampler. It now waits for the thread.
    done, run_dir = run_script(tmp_path, EXIT_DURING_A_SAMPLE, "0.2", "10")
    assert done.returncode == 0, done.stderr
    ended, _waited = done.stdout.split()
    assert ended == "True"
    rec = next(iter(load_record(run_dir).py.values()))
    assert rec.exit_t is not None
    assert all(s.t <= rec.exit_t for s in rec.samples)  # the exit is noted after the last one


def test_a_stuck_sampler_holds_up_the_exit_only_for_some_time(tmp_path):
    done, run_dir = run_script(tmp_path, EXIT_DURING_A_SAMPLE, "30", "1")
    assert done.returncode == 0, done.stderr
    ended, waited = done.stdout.split()
    assert ended == "False" and 0.9 <= float(waited) < 5.0
    assert next(iter(load_record(run_dir).py.values())).exit_t is not None


def test_an_interrupt_while_the_exit_handler_waits_is_not_shown(tmp_path):
    source = """
import _whykilled_hook as hook

def interrupted(timeout=None):
    raise KeyboardInterrupt  # as if Ctrl-C came while the exit handler waited

[thread] = hook._STATE["sampler"].threads
thread.join = interrupted
"""
    done, run_dir = run_script(tmp_path, source)
    assert done.returncode == 0 and done.stderr == ""
    assert next(iter(load_record(run_dir).py.values())).exit_t is not None


def test_stdout_is_line_buffered_only_when_asked(tmp_path):
    script = tmp_path / "job.py"
    script.write_text("import time\nprint('early')\ntime.sleep(30)\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    def first_output_within(seconds, asked):
        reader, writer = os.pipe()
        proc = subprocess.Popen(
            [sys.executable, str(script)],
            env=hook_env(run_dir, WHYKILLED_LINEBUF=file_ids([writer]) if asked else ""),
            stdout=writer,
        )
        os.close(writer)
        try:
            # Wait until the interpreter is past the print, shown by its first stack sample.
            wait_for(lambda: load_record(run_dir).py.get(proc.pid, None) is not None)
            wait_for(lambda: load_record(run_dir).py[proc.pid].samples)
            ready, _, _ = select.select([reader], [], [], seconds)
            return os.read(reader, 100) if ready else b""
        finally:
            proc.kill()
            proc.wait()
            os.close(reader)

    assert first_output_within(10.0, True) == b"early\n"
    assert first_output_within(0.5, False) == b""  # still in the block buffer, as usual


def test_stdout_is_line_buffered_only_in_the_pipes_that_whykilled_reads(tmp_path):
    # Many lines into a file of the job took more than twice the time, and one program of the
    # job met a broken pipe because another one had stopped reading.
    script = tmp_path / "job.py"
    script.write_text("import sys\nprint(sys.stdout.line_buffering, file=sys.stderr)\n")
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out, err = os.pipe(), os.pipe()
    env = hook_env(run_dir, WHYKILLED_LINEBUF=file_ids([out[1], err[1]]))

    def line_buffering(stdout):
        done = subprocess.run(
            [sys.executable, script], env=env, stdout=stdout, stderr=-1, text=True
        )
        assert done.returncode == 0, done.stderr
        return done.stderr

    try:
        assert [line_buffering(end) for _, end in (out, err)] == ["True\n"] * 2
        with open(tmp_path / "output", "w") as file:
            assert line_buffering(file) == "False\n"
        assert line_buffering(subprocess.PIPE) == "False\n"  # not one of whykilled's
    finally:
        for fd in (*out, *err):
            os.close(fd)


def test_the_code_of_the_hook_is_in_no_file_of_the_program(tmp_path):
    # Its functions run in the program around a fork. coverage.py counted them as code of the
    # program, and `coverage report` then stopped, as their file was deleted with the run.
    source = """
import os, sys, types
import _whykilled_hook as hook

def codes(code):
    yield code
    for item in code.co_consts:
        if isinstance(item, types.CodeType):
            yield from codes(item)

seen = set()

def trace(frame, event, arg):
    if frame.f_globals is vars(hook):
        seen.add((frame.f_code.co_filename, frame.f_globals.get("__file__")))

sys.setprofile(trace)
pid = os.fork()
if pid == 0:
    os._exit(0)
sys.setprofile(None)
os.waitpid(pid, 0)
print(seen)
print({c.co_filename for c in codes(hook._Sampler.sample.__code__)}, hasattr(hook, "__file__"))
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout.splitlines() == [
        "{('<whykilled hook>', None)}",
        "{'<whykilled hook>'} False",
    ]


def test_without_a_run_directory_the_hook_does_nothing(tmp_path):
    source = """
import faulthandler, sys, threading
print(sorted(t.name for t in threading.enumerate()), faulthandler.is_enabled())
print(any(p.endswith("_hook") for p in sys.path))
"""
    script = tmp_path / "job.py"
    script.write_text(source)
    env = hook_env(tmp_path)
    del env["WHYKILLED_RUN_DIR"]
    done = subprocess.run(
        [sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=60
    )
    assert done.stdout.splitlines() == ["['MainThread'] False", "False"]
    assert not list(tmp_path.glob("py-*"))


def test_interval_zero_turns_sampling_off(tmp_path):
    source = "import threading\nprint(sorted(t.name for t in threading.enumerate()))\n"
    done, run_dir = run_script(tmp_path, source, WHYKILLED_STACK_INTERVAL="0")
    assert done.stdout.strip() == "['MainThread']"
    assert not list(run_dir.glob("py-*"))


OUTLIVES_THE_RUN = """
import os, shutil, sys, time
import _whykilled_hook as hook

def spin(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(1000))

hook.RUN_CHECK = 0.1
hook._STATE["sampler"].holds[0] = True  # start the thread anew, so that it knows that
hook._STATE["sampler"].pause()
hook._STATE["sampler"].holds.clear()
hook._STATE["sampler"].resume()
spin(0.5)
shutil.rmtree(hook._STATE["sign"])  # as whykilled does when the command has ended
before = time.time()
spin(1.0)
pid = os.fork()
if pid == 0:
    spin(0.3)
    os._exit(0)
os.waitpid(pid, 0)
print(before, hook._STATE["sampler"].finished)
"""


def test_a_process_that_outlives_the_run_stops_writing_to_its_record(tmp_path):
    done, run_dir = run_script(
        tmp_path, OUTLIVES_THE_RUN, flags=("-W", "ignore"), WHYKILLED_FAULTHANDLER="1"
    )
    assert done.returncode == 0 and done.stderr == "", done.stderr
    ended, finished = done.stdout.split()
    records = load_record(run_dir).py
    assert finished == "True" and len(records) == 1  # nothing from the forked process
    samples = next(iter(records.values())).samples
    assert samples and samples[-1].t < float(ended) + 0.7


@pytest.mark.skipif(os.geteuid() != 0, reason="only root can become another user")
def test_a_process_that_gives_up_its_rights_is_sampled_on(tmp_path):
    source = """
import os, time
import _whykilled_hook as hook

def served(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(1000))

hook.RUN_CHECK = 0.1
os.chmod(os.environ["WHYKILLED_RUN_DIR"], 0o700)  # as whykilled makes it
os.setuid(65534)
pid = os.fork()  # the thread starts anew, and knows the shorter time
if pid == 0:
    os._exit(0)
os.waitpid(pid, 0)
served(1.0)
"""
    done, run_dir = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert done.returncode == 0, done.stderr
    parent = min(load_record(run_dir).py.values(), key=lambda rec: rec.started)
    assert parent.exit_t - parent.samples[-1].t < 0.5 and "served" in funcs(parent.last)


def test_a_process_that_starts_after_the_end_of_the_run_writes_nothing(tmp_path):
    source = "import sys; print(sorted(sys.modules['_whykilled_hook']._STATE))"
    run_dir = tmp_path / "run"
    env = hook_env(run_dir, WHYKILLED_FAULTHANDLER="1")
    (run_dir / HOOK_NAME).rmdir()
    command = [sys.executable, "-c", source]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
    assert "sampler" not in done.stdout and list(run_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("change", "written"),
    [
        ((0, 0, 0), True),
        ((1, 0, 0), True),  # as another machine sees it that shares the folder
        ((0, 0, 1), True),  # as from another user namespace
        ((0, 1, 0), False),  # another folder of this user
        ((1, 0, 1), False),  # one of another user, with the same number by chance or design
    ],
    ids=["the same", "another device", "another owner", "another folder", "nearly the same"],
)
def test_the_hook_writes_only_to_the_folder_that_whykilled_made(tmp_path, change, written):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    st = run_dir.stat()
    made = map(operator.add, (st.st_dev, st.st_ino, st.st_uid), change)
    done, _ = run_script(
        tmp_path,
        "print('ran')",
        WHYKILLED_FAULTHANDLER="1",
        WHYKILLED_RUN_FOLDER=":".join(map(str, made)),
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "ran\n", "")
    names = {path.name.rstrip("0123456789.tx") for path in run_dir.iterdir()} - {HOOK_NAME}
    assert names == ({"py-", "fault-"} if written else set())


def test_the_hook_follows_no_link(tmp_path):
    # Its files have names that can be known before they are there.
    mine = tmp_path / "mine"
    run_dir = tmp_path / "run"
    env = hook_env(run_dir, WHYKILLED_FAULTHANDLER="1")
    plant = (
        'for name in py-$$.0 py-$$.1 fault-$$.txt; do ln -s "$1" "$2/$name"; done; exec "$3" -c 0'
    )
    mine.write_text("mine")
    command = ["sh", "-c", plant, "sh", str(mine), str(run_dir), sys.executable]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "") and mine.read_text() == "mine"
    # Nor a link in the place of the folder itself, whoever it belongs to.
    away, instead = tmp_path / "away", tmp_path / "instead"
    env = hook_env(instead)
    instead.rename(away)
    instead.symlink_to(away)
    command = [sys.executable, "-c", "0"]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert (done.returncode, done.stderr) == (0, "")
    assert [path.name for path in away.iterdir()] == [HOOK_NAME]


def test_a_program_that_restarts_itself_leaves_the_stacks_of_the_last_start(tmp_path):
    # The ring of the old program is longer, and so has the higher numbers.
    source = """
import os, sys, time

def work(n):
    return sum(i * i for i in range(n))

def before_the_restart():
    second = os.path.join(os.environ["WHYKILLED_RUN_DIR"], "py-%d.1" % os.getpid())
    while not os.path.getsize(second):
        work(1000)
        time.sleep(0.002)  # a loop of short system calls would keep the lock from the sampler

def after_the_restart():
    time.sleep(0.5)

if len(sys.argv) == 1:
    before_the_restart()
    os.execv(sys.executable, [sys.executable, __file__, "again"])
after_the_restart()
"""
    done, run_dir = run_script(tmp_path, source, WHYKILLED_STACK_BYTES="4096")
    assert done.returncode == 0, done.stderr
    (record,) = load_record(run_dir).py.values()
    assert record.argv[-1] == "again"
    assert {"after_the_restart"} <= {name for s in record.samples for name in funcs(s)}
    assert not any("before_the_restart" in funcs(sample) for sample in record.samples)


def test_sampling_goes_on_when_the_program_has_closed_every_descriptor(tmp_path):
    source = """
import os, sys, time
sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]
real, written = sampler.sample, []

def sample(lag):
    if sampler.lost is None:
        written.append(time.time())
    return real(lag)

def work_until(there_is_one_after):
    latest = time.time() + 60
    while time.time() < latest and not (written and written[-1] > there_is_one_after):
        sum(range(1000))

sampler.sample = sample
work_until(0)
os.closerange(3, 1024)         # what daemonising code does
closed = time.time()
mine = [os.open(f"{sys.argv[1]}/{n}", os.O_WRONLY | os.O_CREAT) for n in range(5)]
print(closed)
work_until(closed + 1.01)
for fd in mine:
    os.write(fd, b"mine\\n")
"""
    files = tmp_path / "files"
    files.mkdir()
    done, run_dir = run_script(tmp_path, source, str(files))
    assert done.returncode == 0, done.stderr
    assert [path.read_text() for path in files.iterdir()] == ["mine\n"] * 5
    closed_at = round(float(done.stdout), 3)  # the record has milliseconds
    rec = next(iter(load_record(run_dir).py.values()))
    assert any(s.t <= closed_at for s in rec.samples)
    assert any(s.t > closed_at + 1.0 for s in rec.samples)
    assert rec.exit_t is not None


CLOSES_EVERYTHING_AT_THE_WORST_TIME = """
import os, sys
import _whykilled_hook as hook

folder, when = sys.argv[1:]
sampler = hook._STATE["sampler"]

def close_everything_after(name):
    real = getattr(hook._real, name)

    def call(*args):
        answer = real(*args)
        setattr(hook._real, name, real)
        os.closerange(3, 1024)
        for n in range(20):
            os.open(f"{folder}/{n}", os.O_WRONLY | os.O_CREAT)
        return answer

    setattr(hook._real, name, call)

if when == "it writes":
    close_everything_after("fstat")  # it has seen that the file is still its own
else:
    close_everything_after("lseek")  # the same, by the position in it
try:
    if when == "it writes in its thread":
        sampler.write_and_wait(b"S 1.000 1=0:1\\n", None, 0)
    else:
        sampler.write(b"S 1.000 1=0:1\\n")
except OSError:
    pass  # there is no such descriptor now
theirs = [os.stat(f"{folder}/{n}") for n in range(20)]
print("bytes", sum(st.st_size for st in theirs))
for fd in range(3, 1024):
    try:
        if any(os.path.samestat(os.fstat(fd), st) for st in theirs):
            print(fd)
    except OSError:
        pass
"""


@pytest.mark.parametrize("when", ["it writes", "it writes in its thread"])
def test_nothing_goes_into_a_file_that_takes_the_place_of_the_samplers(tmp_path, when):
    files = tmp_path / "files"
    files.mkdir()
    done, _ = run_script(
        tmp_path,
        CLOSES_EVERYTHING_AT_THE_WORST_TIME,
        str(files),
        when,
        WHYKILLED_STACK_INTERVAL="1000",
    )
    assert done.returncode == 0, done.stderr
    # Nothing has been written to the program's files, and they are open as it opened them.
    assert done.stdout.split() == ["bytes", "0", *map(str, range(3, 23))]


CLOSES_EVERYTHING_AFTER_EACH_CALL = """
import os, sys
import _whykilled_hook as hook

folder, again = sys.argv[1], sys.argv[2] == "True"
names = {name for name in vars(hook._real) if name[0] != "_"}

def recover(at):
    # After so many calls of the hook, the program closes everything and opens files of its own.
    calls, theirs = 0, []

    def open_as(numbers):
        found = []
        for fd in numbers:
            try:
                there = os.fstat(fd)
            except OSError:
                continue
            found += [(fd, n) for n, st in enumerate(theirs) if os.path.samestat(there, st)]
        return found

    def after(frame, event, function):
        nonlocal calls
        if event not in ("c_return", "c_exception") or function.__name__ not in names:
            return
        if frame.f_code.co_filename == hook._NAME:
            calls += 1
            if calls == at:
                os.closerange(3, 1024)
                for n in range(20):
                    fd = os.open(f"{folder}/{at}-{n}", os.O_WRONLY | os.O_CREAT)
                    theirs.append(os.fstat(fd))
            elif calls > at and open_as(range(23, 300)):
                # To close a second descriptor of a file drops the locks that the program has on it.
                print(f"after call {at}: {function.__name__} has made a copy")

    sampler = hook._STATE["sampler"]
    os.closerange(3, 1024)
    sampler.write(b"S 1.000 1=0:1\\n")
    sampler.lost -= 1.0
    sampler.reopened = again
    sys.setprofile(after)
    try:
        sampler.recover()
    except OSError:
        pass  # the sampler's thread goes on after that
    sys.setprofile(None)
    if calls < at:
        os._exit(1)
    if open_as(range(3, 1024)) != [(n + 3, n) for n in range(20)]:
        print(f"after call {at}: the program has {open_as(range(3, 1024))}")
    for fd in range(23, 200):
        try:
            os.fstat(fd)
        except OSError:
            continue
        print(f"after call {at}: the sampler has a file with the low number {fd}")
    if any(os.stat(f"{folder}/{at}-{n}").st_size for n in range(20)):
        print(f"after call {at}: something was written to a file of the program")
    sys.stdout.flush()
    os._exit(0)

at = 1
while True:
    pid = os.fork()  # so each of them has a sampler and files of its own
    if pid == 0:
        recover(at)
    if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]):
        break
    at += 1
print(at - 1)
"""


@pytest.mark.parametrize("again", [False, True], ids=["the first time", "the second time"])
def test_a_program_may_close_everything_at_any_moment(tmp_path, again):
    # Its own files get the numbers then that those of the sampler had a moment ago.
    files = tmp_path / "files"
    files.mkdir()
    done, _ = run_script(
        tmp_path,
        CLOSES_EVERYTHING_AFTER_EACH_CALL,
        str(files),
        str(again),
        WHYKILLED_STACK_INTERVAL="1000",
        WHYKILLED_FAULTHANDLER="1",
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    *wrong, calls = done.stdout.splitlines()
    assert wrong == [] and int(calls) > 25


@pytest.mark.skipif(
    not getattr(sys, "_is_gil_enabled", lambda: True)(), reason="there is no interpreter lock"
)
def test_the_look_at_the_mark_of_a_file_lets_no_other_thread_run():
    # The sampler closes a file right after that look, and it must still be its own then.
    ticks, going = 0, True

    def run():
        nonlocal ticks
        while going:
            ticks += 1
            time.sleep(0)

    fd = os.open(__file__, os.O_RDONLY | os.O_NONBLOCK)
    interval = sys.getswitchinterval()
    thread = threading.Thread(target=run)
    try:
        sys.setswitchinterval(1000.0)  # so it runs only when this thread gives up the lock
        thread.start()
        time.sleep(0.05)
        before = ticks
        blocking = any(map(os.get_blocking, itertools.repeat(fd, 100_000)))
        after = ticks
    finally:
        going = False
        sys.setswitchinterval(interval)
        thread.join()
        os.close(fd)
    assert not blocking and 0 < before == after


def test_samples_get_in_where_the_position_in_a_file_does_not_tell_its_end(tmp_path):
    # The sampler looks at it to see that the file is still its own. A file system may have
    # another idea of it, or another process may have written to the file.
    source = """
import os, time
import _whykilled_hook as hook

real, calls = os.lseek, []

def lseek(*args):
    calls.append(args)
    return real(*args) + 1

time.sleep(0.2)
hook._real.lseek = lseek
time.sleep(1.0)
print(len(calls))
"""
    done, run_dir = run_script(tmp_path, source)
    # It is asked once, and not again in this segment: that sample came late.
    assert (done.returncode, done.stdout, done.stderr) == (0, "1\n", ""), done.stderr
    (rec,) = load_record(run_dir).py.values()
    assert len(rec.samples) >= 10 and rec.exit_t - rec.samples[-1].t < 0.3
    assert rec.no_room == []


def test_a_program_that_closes_every_descriptor_again_and_again_is_left_alone(tmp_path):
    source = """
import os, sys, time
sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]

def wait(seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        pass

n, latest = 0, time.time() + 60
while not sampler.finished and time.time() < latest:
    os.closerange(3, 1024)
    mine = [os.open(f"{sys.argv[1]}/{n}-{m}", os.O_WRONLY | os.O_CREAT) for m in range(3)]
    wait(0.02)
    for fd in mine:
        os.write(fd, b"mine\\n")
    n += 1
for thread in tuple(sampler.threads):
    thread.join(30.0)
for fd in mine:
    os.close(fd)
print(n, sampler.finished)
print(os.listdir("/dev/fd") if sys.platform == "darwin" else os.listdir("/proc/self/fd"))
"""
    files = tmp_path / "files"
    files.mkdir()
    done, _ = run_script(tmp_path, source, str(files))
    assert done.returncode == 0, done.stderr
    told, left_open = done.stdout.splitlines()
    times, finished = told.split()
    assert finished == "True"
    texts = [path.read_text() for path in files.iterdir()]
    assert len(texts) == 3 * int(times) and set(texts) == {"mine\n"}
    # The sampler has closed its files for good. The 3 is the folder that was listed.
    assert sorted(ast.literal_eval(left_open)) == ["0", "1", "2", "3"]


def test_the_last_look_into_the_files_leaves_none_open(tmp_path):
    source = """
import os, sys, time
import _whykilled_hook as hook

sampler = hook._STATE["sampler"]
opened, real = [], os.dup2

def dup2(low, fd, *more):
    opened.append(fd)
    if len(opened) == 2:
        os.close(low)  # the program closes everything again, and has come as far as this one
    return real(low, fd, *more)

os.closerange(3, 1024)
hook._real.dup2 = dup2
sampler.reopened, sampler.lost = True, time.monotonic() - 2.0
try:
    sampler.recover()
except OSError:
    pass
print(sampler.finished, len(opened))
print(os.listdir("/dev/fd") if sys.platform == "darwin" else os.listdir("/proc/self/fd"))
"""
    done, _ = run_script(tmp_path, source, WHYKILLED_STACK_INTERVAL="1000")
    assert done.returncode == 0, done.stderr
    told, left_open = done.stdout.splitlines()
    assert told == "True 2"
    assert sorted(ast.literal_eval(left_open)) == ["0", "1", "2", "3"]


def test_the_record_says_that_the_program_closed_the_files_for_the_second_time(tmp_path):
    source = """
import os, sys, time
sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]
real, written = sampler.appended, []

def appended(data, done):
    real(data, done)
    written.extend(line for line in data.split(b"\\n") if line[:2] in (b"S ", b"= "))

def work_until(done):
    latest = time.monotonic() + 60
    while time.monotonic() < latest and not done():
        sum(range(1000))

sampler.appended = appended
for _ in range(2):
    written.clear()
    work_until(lambda: written)
    os.closerange(3, 1024)
    work_until(lambda: sampler.lost is not None or sampler.finished)  # it has noticed
work_until(lambda: sampler.finished)
"""
    done, run_dir = run_script(tmp_path, source)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    rec = next(iter(load_record(run_dir).py.values()))
    since, reason = rec.blind
    assert reason == "closed" and rec.samples and rec.samples[-1].t < since


def test_the_latest_stacks_stay_when_the_files_are_closed_twice_in_quick_succession(tmp_path):
    source = """
import os, sys, time
sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]
write, open_files, written = sampler.appended, sampler.open_files, []

def appended(data, done):
    write(data, done)
    written.extend(line for line in data.split(b"\\n") if line[:2] in (b"S ", b"= "))

def work_until(done):
    latest = time.monotonic() + 60
    while time.monotonic() < latest and not done():
        sum(range(1000))

def opened(again):
    open_files(again=again)
    if not sampler.finished:
        os.closerange(3, 1024)  # before there is any sample in the new segment

sampler.appended = appended
work_until(lambda: written)
sampler.open_files = opened
os.closerange(3, 1024)
work_until(lambda: sampler.finished)
"""
    done, run_dir = run_script(tmp_path, source)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    rec = next(iter(load_record(run_dir).py.values()))
    since, reason = rec.blind
    assert reason == "closed" and rec.samples and rec.samples[-1].t < since


@pytest.mark.parametrize("most", [None, 64])
def test_the_files_of_the_program_have_the_same_numbers_as_without_the_hook(tmp_path, most):
    source = """
import os, sys
taken = []
for fd in range(3, 1024):
    try:
        os.fstat(fd)
        taken.append(fd)
    except OSError:
        pass
print(os.open(os.devnull, os.O_RDONLY), len(taken), min(taken))
"""
    script = tmp_path / "job.py"
    script.write_text(source)
    limit = f"ulimit -S -n {most}; " if most else ""
    done = subprocess.run(
        ["sh", "-c", limit + 'exec "$0" "$@"', sys.executable, str(script)],
        env=hook_env(tmp_path, WHYKILLED_FAULTHANDLER="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    first, count, lowest = map(int, done.stdout.split())
    assert first == 3 and count == 3  # both files of the ring, and the one for a crash
    assert lowest == (most - 3 if most else 248)


def test_the_thread_has_ended_at_the_exit_also_when_sampling_was_over(tmp_path):
    source = """
import sys
sampler = sys.modules["_whykilled_hook"]._STATE["sampler"]
sampler.finished = True  # as after the end of the run
print(len(sys._current_frames()))
sampler.mark_exit()
print(len(sys._current_frames()))
"""
    done, _ = run_script(tmp_path, source, WHYKILLED_STACK_INTERVAL="1000")
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["2", "1"]


def test_depth_and_thread_names(tmp_path):
    source = """
import threading, time

def load():
    time.sleep(1.0)

def deep(n):
    if n:
        return deep(n - 1)
    time.sleep(0.8)

threading.Thread(target=load, name="loader").start()
deep(40)
"""
    done, run_dir = run_script(tmp_path, source, WHYKILLED_STACK_DEPTH="5")
    assert done.returncode == 0, done.stderr
    rec = next(iter(load_record(run_dir).py.values()))
    names = set(rec.names.values())
    assert names == {"MainThread", "loader"}
    both = [s for s in rec.samples if len(s.threads) == 2]
    assert both
    sample = both[len(both) // 2]
    main_tid, loader_tid = list(sample.threads)
    assert rec.names[main_tid] == "MainThread"  # the main thread is always listed first
    assert funcs(sample, main_tid) == ["deep"] * 5 and main_tid in sample.cut
    assert funcs(sample, loader_tid)[0] == "load" and loader_tid not in sample.cut


def test_a_thread_can_have_a_name_that_is_no_text(tmp_path):
    source = """
import threading, time

class Odd:
    def __ne__(self, other):
        raise SystemExit("the hook compared it")
    __eq__ = __ne__

for name in (7, Odd(), None, b"bytes", type("Text", (str,), {"__ne__": Odd.__ne__})("mine")):
    thread = threading.Thread(target=time.sleep, args=(0.8,))
    thread.start()  # from Python 3.14 on, this needs a name that is text
    thread._name = name
threading.current_thread()._name = 1.5
time.sleep(0.8)
"""
    done, run_dir = run_script(tmp_path, source)
    assert (done.returncode, done.stderr) == (0, "")
    (rec,) = load_record(run_dir).py.values()
    assert sorted(rec.names.values()) == ["?"] * 5 + ["MainThread"]
    assert len([s for s in rec.samples if len(s.threads) == 6]) >= 3


def test_faulthandler_set_by_the_program_is_left_alone(tmp_path):
    source = "import faulthandler\nprint(faulthandler.is_enabled())\n"
    done, run_dir = run_script(tmp_path, source)
    assert done.stdout.strip() == "False"  # not asked for: left off
    done, run_dir = run_script(
        tmp_path, source, flags=("-X", "faulthandler"), WHYKILLED_FAULTHANDLER="1"
    )
    assert done.stdout.strip() == "True"
    assert not list(run_dir.glob("fault-*"))  # theirs was on first, so ours was not installed
    done, run_dir = run_script(tmp_path, source, WHYKILLED_FAULTHANDLER="1")
    assert done.stdout.strip() == "True"
    assert len(list(run_dir.glob("fault-*"))) == 1


MANY_KINDS_AT_ONCE = """
import faulthandler, os, signal, time

ends_it = {signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT}
ends_it |= {signal.SIGKILL, signal.SIGSTOP}
# SIGCONT and the signals that stop a process take each other away while they wait.
kinds = signal.valid_signals() - ends_it - {signal.SIGCONT}
got = []
for kind in kinds:
    signal.signal(kind, lambda signum, frame: got.append(signum))

def all_at_once():
    del got[:]
    signal.pthread_sigmask(signal.SIG_BLOCK, kinds)
    for kind in kinds:
        os.kill(os.getpid(), kind)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, kinds)
    end = time.monotonic() + 10  # the sampler's thread can take those of a crash, as SIGTRAP
    while len(got) < len(kinds) and time.monotonic() < end:
        time.sleep(0.001)
    print(faulthandler.is_enabled(), sorted(got) == sorted(kinds), flush=True)

all_at_once()
pid = os.fork()
if pid == 0:
    all_at_once()
    os._exit(0)
signal.signal(signal.SIGCHLD, signal.SIG_DFL)
print(os.waitpid(pid, 0)[1])
"""


@pytest.mark.parametrize("interval", ["0", "0.01"])
def test_many_kinds_of_signals_at_the_same_moment_do_not_end_the_program(tmp_path, interval):
    # The first faulthandler.enable() gives the thread that calls it a second stack for signal
    # handlers. On Linux that has room for about five, and the kernel then ended the program.
    done, _ = run_script(
        tmp_path,
        MANY_KINDS_AT_ONCE,
        flags=("-W", "error"),
        WHYKILLED_STACK_INTERVAL=interval,
        WHYKILLED_FAULTHANDLER="1",
    )
    assert (done.returncode, done.stderr) == (0, ""), done
    assert done.stdout.splitlines() == ["True True", "True True", "0"]


def test_faulthandler_is_set_up_while_a_profile_is_on(tmp_path):
    # A thread does that on Linux. The sampler's thread waits for the end of a profile.
    site = tmp_path / "theirs"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import cProfile\ncProfile.Profile().enable()\n")
    done, run_dir = run_script(
        tmp_path,
        "import faulthandler, os\nprint(faulthandler.is_enabled(), os.getpid())\n",
        PYTHONPATH=os.pathsep.join([HOOK_DIR, str(site)]),
        WHYKILLED_STACK_INTERVAL="0",
        WHYKILLED_FAULTHANDLER="1",
    )
    enabled, pid = done.stdout.split()
    assert (done.returncode, done.stderr) == (0, ""), done
    assert enabled == "True"
    assert load_record(run_dir).watched == {int(pid)}


FORKS_WHERE_NO_THREAD_IS_ALLOWED = (
    STACKS
    + """
import sys, threading

allowed = False

def crunch():
    end = time.monotonic() + 0.3
    while time.monotonic() < end:
        sum(range(100))
    if allowed:
        compute_until(stacks() + 2)

def child():
    pid = os.fork()
    if pid == 0:
        crunch()
        os._exit(0)
    os.waitpid(pid, 0)
    return pid

crunch()
first = child()
if sys.argv[1] == "allow":
    threading.stack_size(0)  # the usual one
    allowed = True
print(os.getpid(), first, child())
crunch()
"""
)


@pytest.mark.parametrize("later", ["allow", "refuse"])
def test_a_process_that_gets_no_thread_for_the_sampler_says_so(tmp_path, later):
    # As at the limit of `ulimit -u` or of a cgroup. No machine has room for such a stack.
    site = tmp_path / "theirs"
    site.mkdir()
    (site / "sitecustomize.py").write_text("import threading\nthreading.stack_size(1 << 48)\n")
    done, run_dir = run_script(
        tmp_path,
        FORKS_WHERE_NO_THREAD_IS_ALLOWED,
        later,
        PYTHONPATH=os.pathsep.join([HOOK_DIR, str(site)]),
        WHYKILLED_FAULTHANDLER="1",
    )
    assert (done.returncode, done.stderr) == (0, ""), done
    record = load_record(run_dir)
    pids = [int(pid) for pid in done.stdout.split()]
    assert record.watched == set(record.py) == set(pids)  # a crash would be noted in each
    parent, first, second = (record.py[pid] for pid in pids)
    assert first.blind[1] == "no-thread" and not first.samples
    assert parent.exit_t is not None
    for rec in (parent, second):  # the sampler of the parent starts anew after each fork
        if later == "allow":
            assert rec.blind is None
            assert any("crunch" in funcs(sample) for sample in rec.samples)
        else:
            assert rec.blind[1] == "no-thread" and not rec.samples


SETS_UP_FAULTHANDLER_ITSELF = """
import faulthandler, os, shutil, sys, time
import _whykilled_hook as hook

what, log = sys.argv[1:]
if what == "enable, with every file closed":
    os.closerange(3, 1024)
if what == "disable":
    faulthandler.disable()
else:
    faulthandler.enable(file=open(log, "w"))

calls = []  # what the hook does to it from now on

def noted(name):
    real = getattr(faulthandler, name)

    def call(*args, **kwargs):
        calls.append(name)
        return real(*args, **kwargs)

    setattr(faulthandler, name, call)

noted("enable")
noted("disable")
if what == "enable, and the run ends":
    shutil.rmtree(hook._STATE["sign"])  # as whykilled does when the command has ended
end = time.monotonic() + 1.5
while time.monotonic() < end:
    sum(range(1000))
pid = os.fork()
if pid == 0:
    print(calls, faulthandler.is_enabled(), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
print(calls, faulthandler.is_enabled())
"""


HANDLES_ABORTS_ITSELF = """
import ctypes, os, signal, sys, time

libc, answer = ctypes.CDLL(None), ctypes.create_string_buffer(256)

def handled_by(signum):  # what the kernel calls for it. No signal is sent.
    assert libc.sigaction(int(signum), None, answer) == 0
    return answer.raw[: ctypes.sizeof(ctypes.c_void_p)]

def handler(signum, frame):
    pass

signal.signal(signal.SIGUSR1, handler)  # Python has one C function for all of them
for name in ("SIGABRT", "SIGBUS", "SIGFPE", "SIGILL"):
    signal.signal(getattr(signal, name), handler)

def kept():
    mine = handled_by(signal.SIGUSR1)
    names = ("SIGABRT", "SIGBUS", "SIGFPE", "SIGILL")
    return [name for name in names if handled_by(getattr(signal, name)) == mine]

pid = os.fork()
if pid == 0:
    print("child", *kept(), flush=True)
    os._exit(0)
os.waitpid(pid, 0)
print("parent", *kept())
for _ in range(2):  # the second time, the hook gives up
    os.closerange(3, 1024)
    time.sleep(1.5)
    print("closed", *kept())
"""


def test_a_program_keeps_its_own_handlers_for_the_signals_of_a_crash(tmp_path):
    # faulthandler.disable() puts back what was set for them at the start of the program. The
    # hook called it in every child, and after the program had closed all descriptors.
    done, _ = run_script(
        tmp_path, HANDLES_ABORTS_ITSELF, flags=("-W", "ignore"), WHYKILLED_FAULTHANDLER="1"
    )
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    names = "SIGABRT SIGBUS SIGFPE SIGILL"
    want = ["child", "parent", "closed", "closed"]
    assert done.stdout.splitlines() == [f"{when} {names}" for when in want]


@pytest.mark.parametrize(
    "what",
    ["enable", "enable, with every file closed", "enable, and the run ends", "disable"],
)
def test_what_the_program_does_with_faulthandler_later_is_left_alone(tmp_path, what):
    home = tmp_path / "whykilled-hook"
    home.mkdir()
    (home / "sitecustomize.py").write_bytes(Path(HOOK_DIR, "sitecustomize.py").read_bytes())
    done, _ = run_script(
        tmp_path,
        SETS_UP_FAULTHANDLER_ITSELF,
        what,
        str(tmp_path / "crash.log"),
        PYTHONPATH=str(home),
        WHYKILLED_FAULTHANDLER="1",
    )
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert done.stdout == f"[] {what != 'disable'}\n" * 2


def test_a_sample_delayed_by_native_code_says_how_late_it_was(tmp_path):
    source = """
import time

def spin(seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        pass

def native_call_that_keeps_the_lock():
    started = time.monotonic()
    sum(range(40_000_000))  # C code that does not release the interpreter lock
    print(time.monotonic() - started)

spin(0.3)
native_call_that_keeps_the_lock()
spin(0.3)
"""
    done, run_dir = run_script(tmp_path, source)
    assert done.returncode == 0, done.stderr
    rec = next(iter(load_record(run_dir).py.values()))
    held = float(done.stdout)
    late = max(rec.samples, key=lambda s: s.lag)
    assert late.lag >= held - 0.1  # due during the call, and taken when the lock was free


WHERE_FINALIZERS_RUN = """
import _thread, gc, sys, time, types
import _whykilled_hook as hook

main, elsewhere, taken = _thread.get_ident(), [], []
sampler = hook._STATE["sampler"]
take = sampler.sample

def counted(lag):
    lines = take(lag)
    taken.append(None)
    return lines

sampler.sample = counted

class Thing:
    def __init__(self, cycle):
        self.me = self if cycle else None

    def __del__(self):
        if _thread.get_ident() != main:
            elsewhere.append(1)

def cycle():
    Thing(True)

def local():
    thing = Thing(False)
    return thing.me

if sys.argv[1] == "cycles":
    gc.set_threshold(5)  # so the few objects that the sampler makes for a sample are too many
    seen = len(taken)
    while len(taken) < seen + 2:  # it can be in the midst of one, and that goes on with the 5
        time.sleep(0.001)
    each = cycle
else:
    each, real = local, hook._json

    def slow(value):  # it describes a function that it has not seen before
        time.sleep(0.002)  # and the program goes on
        return real(value)

    hook._json = slow

began = time.monotonic()
while time.monotonic() < began + (1.5 if len(taken) >= 30 else 60):
    # A new function each time, so that there is one to describe in each sample.
    types.FunctionType(each.__code__.replace(co_name="new"), globals())()
print(len(elsewhere), len(taken) >= 30)
"""


@pytest.mark.parametrize("what", ["cycles", "locals"])
def test_no_finalizer_of_the_program_runs_in_the_thread_of_the_sampler(tmp_path, what):
    # Its garbage was collected there now and then. Tk aborts a program for that, and sqlite3
    # left out what was not saved yet. What a function had in its local variables could end
    # there as well, when the function came back while the sampler looked at its frame.
    done, run_dir = run_script(
        tmp_path, WHERE_FINALIZERS_RUN, what, WHYKILLED_STACK_INTERVAL="0.001"
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, "0 True\n", ""), done.stderr
    (rec,) = load_record(run_dir).py.values()
    assert len(rec.samples) >= 30


SETTINGS_OF_THE_COLLECTOR = """
import gc, time
import _whykilled_hook as hook

def watch(seconds):
    seen = []
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        seen.append((gc.isenabled(), gc.get_threshold()))
    return seen

def settled(want):
    end = time.monotonic() + 10.0
    while gc.get_threshold() != want and time.monotonic() < end:
        time.sleep(0.001)
    return gc.get_threshold() == want

def hardly_ever_raised():
    # On a busy machine the sampler can lose the processor in the midst of its work, and the
    # program goes on with the raised limit for some milliseconds. So one good spell will do.
    for _ in range(20):
        seen = watch(0.2)
        states.update(state for state, _ in seen)
        if sum(threshold != mine for _, threshold in seen) < 0.1 * len(seen):
            return True
    return False

for enabled, first in ((True, 700), (False, 700), (True, 50), (True, 0), (False, 0)):
    (gc.enable if enabled else gc.disable)()
    gc.set_threshold(first, 7, 8)
    mine = gc.get_threshold()  # some versions leave out the last one
    states = set()
    print(hardly_ever_raised(), states == {enabled}, settled(mine))

# It read the limit while the sampler was at work, and puts that back, or ten times as much.
gc.set_threshold(700, 7, 8)
time.sleep(0.05)
for times in (1, 10):
    gc.set_threshold(times * hook._FAR, *mine[1:])
    print(settled((times * 700, *mine[1:])))

# With 0 the collector is off, and with more than the raised limit it is nearly so. If either
# changed for a moment, a collection could begin there and then.
for first in (0, hook._FAR + 1, 1 << 30):
    gc.set_threshold(first, 7, 8)
    print({threshold[0] for _, threshold in watch(0.5)} == {first})
    gc.set_threshold(hook._FAR, *mine[1:])  # read before that, and put back now
    print(settled((7000, *mine[1:])))
"""


def test_the_collector_stays_as_the_program_has_set_it(tmp_path):
    done, _ = run_script(tmp_path, SETTINGS_OF_THE_COLLECTOR, WHYKILLED_STACK_INTERVAL="0.001")
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout.splitlines() == ["True True True"] * 5 + ["True"] * 8


@pytest.mark.parametrize("limit", [0, 1 << 30])
def test_a_collector_that_the_program_has_turned_off_stays_off(tmp_path, limit):
    # The sampler raised a limit of 0 as well. After 20 million objects a collection began
    # in its thread. A few thousand are enough here.
    source = """
import gc, sys, time
import _whykilled_hook as hook

sampler = hook._STATE["sampler"]
sampler.pause()
hook._FAR, hook._RAISED = 5003, (5003,) * len(hook._RAISED)
hook._LOW = tuple(range(*ends).__contains__ for ends in ((1, 5003), (5003, 1 << 31, 5003)))

phases = []
gc.set_threshold(int(sys.argv[1]))
gc.collect()
gc.callbacks.append(lambda phase, _: phases.append(phase))
sampler.resume()
keep = [[] for _ in range(20_000)]
time.sleep(0.5)
print(phases, gc.get_count()[0] > 19_000)
gc.callbacks.clear()
"""
    done, run_dir = run_script(tmp_path, source, str(limit), WHYKILLED_STACK_INTERVAL="0.001")
    assert (done.returncode, done.stdout, done.stderr) == (0, "[] True\n", ""), done.stderr
    (rec,) = load_record(run_dir).py.values()
    assert len(rec.samples) >= 10


def test_a_limit_that_the_program_sets_just_as_the_sampler_begins_stays(tmp_path):
    # Another thread can set it between any two steps of the sampler that are in Python.
    source = """
import gc
import _whykilled_hook as hook

gc.set_threshold(700, 7, 8)
was = gc.get_threshold()
gc.set_threshold(*hook._RAISED)
gc.set_threshold(5000)  # the program, in the midst of _meanwhile()
hook._raised([was])
print(gc.get_threshold()[0])
"""
    done, _ = run_script(tmp_path, source, WHYKILLED_STACK_INTERVAL="1000")
    assert (done.returncode, done.stdout, done.stderr) == (0, "5000\n", "")


def test_a_child_of_c_code_gets_the_collector_as_the_program_has_set_it(tmp_path):
    # There is no hook before such a fork in Python 3.11 and older. The thread of the sampler
    # can be at work then, and it is not there in the child to put the limit back.
    source = """
import gc, os
import _whykilled_hook as hook

gc.set_threshold(123, 7, 8)
mine = gc.get_threshold()
hook._THRESHOLDS[0] = mine
gc.set_threshold(*hook._RAISED)  # as it is while the sampler is at work
pid = os.fork.__wrapped__()
if pid == 0:
    print(gc.get_threshold() == mine, flush=True)
    os._exit(0)
os.waitpid(pid, 0)
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"), WHYKILLED_STACK_INTERVAL="1000")
    assert (done.returncode, done.stdout, done.stderr) == (0, "True\n", ""), done.stderr


HOOKS_FOR_TOOLS = pytest.mark.skipif(
    sys.version_info < (3, 12), reason="a profiler gets the calls of its own thread only"
)

PROFILES = """
import cProfile, os, pstats, time

def leaf():
    time.sleep(0.002)

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

def work(step):
    begin = time.perf_counter()
    for _ in range(5):
        leaf()
        step()
    return time.perf_counter() - begin

for step, count in ((leaf, 40), (fork, 10)):
    wrong = 0
    for _ in range(count):
        profile = cProfile.Profile()
        took = profile.runcall(work, step)
        lines = {f.__name__: f.__code__.co_firstlineno for f in (leaf, fork, work)}
        rows = pstats.Stats(profile).stats
        rows = {name: row for (_, line, name), row in rows.items() if lines.get(name) == line}
        # The time of the function has what it measured itself in it.
        right = rows["work"][3] >= took and rows["leaf"][3] >= 0.002 * rows["leaf"][0]
        wrong += not right or rows["work"][0] != 1 or rows[step.__name__][0] < 5
    print(step.__name__, wrong)
"""


def test_the_numbers_of_a_profile_are_right(tmp_path):
    # Since Python 3.12, cProfile takes the calls of all threads for those of one.
    done, _ = run_script(tmp_path, PROFILES, WHYKILLED_STACK_INTERVAL="0.001")
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout.splitlines() == ["leaf 0", "fork 0"]


PROFILED = (
    STACKS
    + """
import cProfile, os, signal, sys, time

def spin(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(1000))

def before():
    compute_until(stacks() + 2)

def during():
    spin(0.2)
    pid = os.fork()
    if pid == 0 and sys.argv[1] == "goes on":
        profile.disable()
        after()
        os._exit(0)
    if pid == 0:
        os.kill(os.getpid(), signal.SIGKILL)
    print(pid, flush=True)
    os.waitpid(pid, 0)

def after():
    compute_until(stacks() + 2)

profile = cProfile.Profile()
before()
profile.enable()
during()
if sys.argv[1] == "is killed":
    os.kill(os.getpid(), signal.SIGKILL)
profile.disable()
try:
    sys.monitoring.use_tool_id(2, 5)  # not a name
except (TypeError, ValueError):
    pass
after()
"""
)


@HOOKS_FOR_TOOLS
@pytest.mark.parametrize("what", ["goes on", "is killed"])
def test_the_record_says_that_there_are_no_stacks_beside_a_profiler(tmp_path, what):
    done, run_dir = run_script(tmp_path, PROFILED, what)
    assert (done.returncode, done.stderr) == (0 if what == "goes on" else -9, ""), done.stderr
    records = load_record(run_dir).py
    child = records.pop(int(done.stdout))
    (parent,) = records.values()
    seen = {func for sample in parent.samples for func in funcs(sample)}
    assert "before" in seen and "during" not in seen
    of_child = {func for sample in child.samples for func in funcs(sample)}
    if what == "goes on":
        assert "after" in seen and "after" in of_child
        assert parent.blind is None and child.blind is None
    else:
        assert parent.blind[1] == child.blind[1] == "profiler" and not child.samples
        assert parent.samples[-1].t <= parent.blind[0]


SIGNALS_BESIDE_PROFILES = """
import cProfile, random, signal, sys, time
import _whykilled_hook as hook

class Timeout(Exception):
    pass

armed = raised = False

def handler(*_):
    global raised
    if armed:  # else it comes late: the timer had run out just before it was stopped
        raised = True
        raise Timeout

signal.signal(signal.SIGALRM, handler)
sampler = hook._STATE["sampler"]
monitoring = sys.monitoring
chance = random.Random(7)
# What Python makes of it, also without this module. The last one while enable() runs, up to 3.13.
expected = (Timeout, MemoryError, ValueError)
end = time.monotonic() + 1.5
while time.monotonic() < end:
    profile = cProfile.Profile()
    enabled = raised = False
    try:
        armed = True
        try:
            signal.setitimer(signal.ITIMER_REAL, chance.uniform(5e-6, 6e-4))
            profile.enable()
            enabled = True
            profile.disable()
            time.sleep(0.001)
        finally:
            armed = False
            signal.setitimer(signal.ITIMER_REAL, 0)
    except expected as exc:
        if isinstance(exc, ValueError):
            assert raised and not enabled and sys.version_info < (3, 14), exc
    # It runs or it does not. One that was interrupted leaves nothing behind.
    assert monitoring.get_tool(2) is None or monitoring.get_events(2)
    profile.disable()
    assert monitoring.get_tool(2) is None
    assert hook.PROFILER not in sampler.holds
    assert [thread.asked for thread in sampler.threads] == [False]
[thread] = sampler.threads
while thread.resting:  # the stacks come back without another profile
    time.sleep(0.01)
"""


@HOOKS_FOR_TOOLS
def test_signals_that_come_as_a_profile_starts_or_stops(tmp_path):
    done, _ = run_script(tmp_path, SIGNALS_BESIDE_PROFILES)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr


@HOOKS_FOR_TOOLS
def test_profiles_in_several_threads(tmp_path):
    # Only one can run at a time, and Python refuses the others. None may take its place.
    source = """
import cProfile, sys, threading, time

running, wrong = [], []

def profiles():
    while time.monotonic() < end:
        profile = cProfile.Profile()
        try:
            profile.enable()
        except ValueError as exc:
            if "already" not in str(exc):
                wrong.append(f"enable: {exc}")
            continue
        running.append(profile)
        if len(running) > 1:
            wrong.append("two at once")
        running.remove(profile)
        try:
            profile.disable()
        except ValueError as exc:
            wrong.append(f"disable: {exc}")

sys.setswitchinterval(1e-5)
end = time.monotonic() + 1.5
threads = [threading.Thread(target=profiles) for _ in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
print(wrong[:5], sys.monitoring.get_tool(2))
"""
    done, _ = run_script(tmp_path, source)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "[] None\n"


@HOOKS_FOR_TOOLS
def test_no_python_code_of_the_thread_runs_beside_a_profile(tmp_path):
    source = """
import cProfile, os, sys, threading, time
import _whykilled_hook as hook

def spin(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        sum(range(1000))

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

def after():
    spin(0.5)

def look(code, *_):
    if threading.get_ident() != main:
        seen.append(code.co_name)

main, seen = threading.get_ident(), []
mine, events = 4, sys.monitoring.events
sys.monitoring.use_tool_id(mine, "test")
wanted = (events.PY_START, events.PY_RETURN, events.CALL)
for event in wanted:
    sys.monitoring.register_callback(mine, event, look)
profile, rests = cProfile.Profile(), []
for _ in range(3):
    profile.enable()
    sys.monitoring.set_events(mine, sum(wanted))
    spin(0.25)
    fork()  # the thread ends for that, and a new one begins
    spin(0.25)
    sys.monitoring.set_events(mine, 0)
    rests += [len(thread.resting) for thread in hook._STATE["sampler"].threads]
    profile.disable()
print(seen, rests)
after()
"""
    done, run_dir = run_script(tmp_path, source, flags=("-W", "error"))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "[] [1, 1, 1]\n"
    parent = min(load_record(run_dir).py.values(), key=lambda rec: rec.started)
    first = next(sample for sample in parent.samples if "after" in funcs(sample))
    assert first.lag < 0.4  # it was not due while the profile ran


@HOOKS_FOR_TOOLS
def test_only_a_fork_waits_until_the_kernel_has_dropped_the_thread(tmp_path):
    # A short profile took ten times as long for that where a processor was hard to get.
    source = """
import cProfile, os
import _whykilled_hook as hook

def fork():
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)

waited = []
hook._wait_gone = waited.append
[thread] = hook._STATE["sampler"].threads
profile = cProfile.Profile()
profile.enable()
profile.disable()
print(waited)
profile.enable()
[thread] = hook._STATE["sampler"].threads
fork()
profile.disable()
print(waited == [thread.native_id])
fork()
print(len(waited), None in waited)
"""
    done, _ = run_script(tmp_path, source, flags=("-W", "ignore"))
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout.splitlines() == ["[]", "True", "2 False"]


@HOOKS_FOR_TOOLS
def test_a_tool_that_is_no_profiler_does_not_stop_the_stacks(tmp_path):
    source = (
        STACKS
        + """
import sys

def covered():
    compute_until(stacks() + 2)

sys.monitoring.use_tool_id(sys.monitoring.COVERAGE_ID, "coverage")
covered()
sys.monitoring.free_tool_id(sys.monitoring.COVERAGE_ID)
print(sys.monitoring.use_tool_id.__name__, sys.monitoring.free_tool_id.__name__)
"""
    )
    done, run_dir = run_script(tmp_path, source)
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    assert done.stdout == "use_tool_id free_tool_id\n"
    (rec,) = load_record(run_dir).py.values()
    assert any("covered" in funcs(sample) for sample in rec.samples)


def test_a_look_at_the_stacks_keeps_no_frame(tmp_path):
    source = """
import sys, threading
import _whykilled_hook as hook

def wait(started, stop):
    frames.append(sys._getframe())
    started.set()
    stop.wait()

frames, started, stop = [sys._getframe()], threading.Event(), threading.Event()
thread = threading.Thread(target=wait, args=(started, stop), daemon=True)
thread.start()
started.wait()
before = [sys.getrefcount(frame) for frame in frames]
main, other = hook._stacks([threading.get_ident(), thread.ident], 3)
print([sys.getrefcount(frame) for frame in frames] == before)
print([code.co_name for code, _ in main], [code.co_name for code, _ in other])
print(main[1:] == [(frames[0].f_code, line) for _, line in main[1:]] and len(other))
try:
    hook._stacks([threading.get_ident(), 12345], 3)
except KeyError:
    print("one has ended")
stop.set()
"""
    done, _ = run_script(tmp_path, source, WHYKILLED_STACK_INTERVAL="1000")
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    kept, names, depth, ended = done.stdout.splitlines()
    assert kept == "True" and ended == "one has ended" and depth == "3", done.stdout
    assert names == "['_stacks', '<module>'] ['wait', 'wait', 'wait']"


def test_a_thread_that_ends_as_the_sampler_looks_at_the_stacks(tmp_path):
    source = """
import sys, time
import _whykilled_hook as hook

real, answers = sys._current_frames, []

def current_frames():
    frames = real()
    if len(answers) % 4 == 0:
        frames[12345] = sys._getframe()  # there is one more, which has ended by the next call
    answers.append(None)
    return frames

hook._real.current_frames = current_frames

def work():
    time.sleep(0.5)

work()
"""
    done, run_dir = run_script(tmp_path, source, WHYKILLED_DEBUG="1")
    assert (done.returncode, done.stderr) == (0, ""), done.stderr
    (rec,) = load_record(run_dir).py.values()
    assert sum("work" in funcs(sample) for sample in rec.samples) >= 5
    assert all(12345 not in sample.threads for sample in rec.samples)


FAKE_CLOCK = """
import time
import _whykilled_hook as hook

sampler = hook._STATE["sampler"]
sampler.pause()
now = [100.0]
delays = [0.0, 0.02, 0.0, 0.75, 0.0, 0.0, 0.0]  # how much later than asked each wait returns
inside = [0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0]  # how long native code keeps the lock in a sample

def wait(blocking, interval):
    if not delays:
        return True  # asked to stop
    now[0] += interval + delays.pop(0)
    return False

sampler.begun, sampler.due = now[0], now[0] + sampler.interval
hook._real.monotonic = lambda: now[0]
take, lags = sampler.sample, []

def sample(lag):
    lags.append(round(lag, 6))
    lines = take(lag)
    now[0] += inside.pop(0)
    return lines

sampler.sample = sample
sampler.open_files()
sampler.run(wait, False)
print(lags)
del lags[:]
delays[:], inside[:] = [0.0], [0.0, 0.0]
now[0] += 5.0
sampler.run(wait, True)  # none was due while the thread rested beside a profiler, and one is now
hook._real.monotonic = time.monotonic
print(lags)
"""


def test_only_a_late_sample_is_marked_as_late(tmp_path):
    done, run_dir = run_script(tmp_path, FAKE_CLOCK)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "[0.0, 0.02, 0.0, 0.75, 0.0, 0.5, 0.0]\n[0.0, 0.0]\n"
    rec = next(iter(load_record(run_dir).py.values()))
    lags = [s.lag for s in rec.samples[-9:-2]]
    assert lags == [0.0, 0.0, 0.0, 0.75, 0.0, 0.5, 0.0]  # 0.02 s is nothing


# ------------------------------------------- the job behaves as it does without the hook


def test_a_program_that_joins_every_thread_comes_to_its_end(tmp_path):
    source = """
import threading

assert threading.active_count() == 1, threading.enumerate()
for thread in threading.enumerate():
    if thread is not threading.current_thread():
        thread.join()
print("done")
"""
    done, run_dir = run_script(tmp_path, source, timeout=30)
    assert done.stdout == "done\n" and done.stderr == ""


def test_a_signal_that_the_program_blocks_waits_for_the_program(tmp_path):
    # The usual way to handle SIGTERM in one place: block it, and collect it with sigwait().
    # The kernel gives a signal for the process to any thread that does not block it.
    source = """
import os, signal, time

def collect():
    for _ in range(20):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.005)
        assert signal.sigwait({signal.SIGTERM}) == signal.SIGTERM

signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
collect()
pid = os.fork()
collect()  # the sampler was started again, here and in the child
if pid == 0:
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
print("checkpoint saved")
"""
    done, run_dir = run_script(tmp_path, source)
    assert done.returncode == 0, done.stderr
    assert done.stdout == "checkpoint saved\n"
    assert len(load_record(run_dir).py) == 2


def test_the_signal_mask_of_the_program_is_not_changed(tmp_path):
    source = """
import os, signal

def blocked():
    return sorted(signal.pthread_sigmask(signal.SIG_BLOCK, ()))

assert blocked() == []
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1})
pid = os.fork()
assert blocked() == [signal.SIGUSR1]
if pid == 0:
    os._exit(0)
assert os.waitpid(pid, 0)[1] == 0
print("unchanged")
"""
    done, _ = run_script(tmp_path, source)
    assert done.stdout == "unchanged\n", done.stderr


def test_the_hook_imports_only_what_is_built_into_the_interpreter(tmp_path):
    # Every Python process of the job pays for these imports. json alone costs milliseconds.
    source = """
import sys
later = sys.modules.get("_posixsubprocess")  # only a stand-in until something uses it
print(*[n for n in sys.modules if n != "_posixsubprocess" or hasattr(later, "__file__")])
print(*sys.builtin_module_names)
"""
    with_hook, run_dir = run_script(tmp_path, source, WHYKILLED_FAULTHANDLER="1")
    assert list(run_dir.glob("py-*"))
    loaded, builtin = (set(line.split()) for line in with_hook.stdout.splitlines())
    without, _ = run_script(tmp_path, source, PYTHONPATH="")
    extra = loaded - set(without.stdout.split()) - builtin
    # Both are the hook itself, and some Pythons, such as Homebrew's, have a sitecustomize.
    assert extra - {"sitecustomize"} == {"_whykilled_hook"}


def test_subprocess_gets_the_real_module_in_place_of_the_stand_in(tmp_path):
    source = """
import inspect, sys, warnings  # importlib.machinery loads the last one by itself on 3.14

inspect.getmodule(inspect.currentframe())  # looks at the attributes of every module
# So does a program that looks for plugins. It makes no copy of the list first, and an
# import would change the list while it goes through it.
for name, module in sys.modules.items():
    getattr(module, "no_such_name", None), getattr(module, "__spec__", None)

def complaint(module):
    try:
        module.no_such_name
    except AttributeError as exc:
        return str(exc)

import _posixsubprocess as first
said = complaint(first)
import subprocess, _posixsubprocess

assert sys.modules["_posixsubprocess"] is _posixsubprocess and _posixsubprocess.__spec__
assert first.fork_exec is _posixsubprocess.fork_exec
assert said == complaint(_posixsubprocess)
print(said)
print(subprocess.run([sys.executable, "-S", "-c", "print(1)"], capture_output=True).stdout)
"""
    done, _ = run_script(tmp_path, source)
    assert done.returncode == 0 and done.stderr == "", done.stderr
    assert done.stdout == "module '_posixsubprocess' has no attribute 'no_such_name'\nb'1\\n'\n"


def test_the_stand_in_has_the_spec_of_the_real_module(tmp_path):
    source = """
import importlib.util

spec = importlib.util.find_spec("_posixsubprocess")
print(spec.name, spec.origin, type(spec.loader))
"""
    done, _ = run_script(tmp_path, source)
    plain = subprocess.run(
        [sys.executable, str(tmp_path / "job.py")], capture_output=True, text=True, timeout=60
    )
    assert done.returncode == 0 and done.stdout == plain.stdout, (done, plain)


def test_names_are_written_the_way_json_reads_them(tmp_path):
    source = r"""
import json
from _whykilled_hook import _json

odd = ["plain", "", 'quote " and \\ backslash', "tab\t newline\n nul\0 del\x7f",
       "caf\u00e9 \u2028", "\U0001f600", "undecodable \udcff", -1, 2.5, None]
for value in (*odd, odd, {"key": odd, "n": 1}):
    text = _json(value)
    assert text.isascii() and text.isprintable(), text
    assert json.loads(text) == value, (value, text)
print("same")
"""
    done, _ = run_script(tmp_path, source)
    assert done.stdout == "same\n", done.stderr


# --------------------------------------- where stacks are not safe to read, none are taken

INTERPRETERS = """
import sys, threading, time
if sys.version_info >= (3, 13):
    import _interpreters as interpreters
    run = interpreters.exec
else:
    import _xxsubinterpreters as interpreters
    run = interpreters.run_string

def spin(seconds):
    deadline = time.time() + seconds
    while time.time() < deadline:
        pass

def alone_again():
    spin(0.5)

WORK = '''
import time

def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)

deadline = time.time() + 0.7
while time.time() < deadline:
    fib(12)
'''

spin(0.2)
made = [interpreters.create() for _ in range(3)]
threads = [threading.Thread(target=run, args=(each, WORK)) for each in made]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
if "leave" not in sys.argv:
    for each in made:
        interpreters.destroy(each)
    alone_again()
print("done")
"""


def test_other_interpreters_do_not_crash_and_leave_the_record_alone(tmp_path):
    # On Python 3.12 to 3.14 a job that did this was aborted by the sampler: one interpreter
    # freed the frame objects that another had made. And every interpreter that the program
    # added wrote its own record over that of the first, because they share a pid.
    done, run_dir = run_script(tmp_path, INTERPRETERS, WHYKILLED_STACK_INTERVAL="0.005")
    assert done.returncode == 0 and done.stdout == "done\n", done.stderr
    rec = next(iter(load_record(run_dir).py.values()))
    stacks = [funcs(s) for s in rec.samples if s.threads]  # none before the script's first line
    assert all("?" not in names for names in stacks), stacks[-3:]
    assert rec.exit_t is not None
    if sys.version_info[:2] == (3, 12):
        assert rec.blind[1] == "interpreters"  # for good, once the program has the module
    else:
        assert any("alone_again" in names for names in stacks), stacks[-3:]  # it went on
        assert rec.blind is None


INTERPRETERS_AT_ANY_MOMENT = """
import _thread, sys, time
import _whykilled_hook as hook

main = _thread.get_ident()
pauses = []

def pause(*_):
    if _thread.get_ident() != main:
        pauses.append(1)
        time.sleep(0.002)

watch = sys.monitoring
watch.use_tool_id(3, "pause")
watch.register_callback(3, watch.events.INSTRUCTION, pause)
sampler = type(hook._STATE["sampler"])
for function in (sampler.sample, sampler.look, hook._stacks, hook._frames):
    watch.set_local_events(3, function.__code__, watch.events.INSTRUCTION)

if sys.version_info >= (3, 13):
    import _interpreters as interpreters
else:
    import _xxsubinterpreters as interpreters

deadline = time.monotonic() + 4
while time.monotonic() < deadline:
    interpreters.destroy(interpreters.create())
    time.sleep(0.02)
print("done", len(pauses) > 100)
"""


@pytest.mark.skipif(sys.version_info < (3, 12), reason="sys.monitoring came with Python 3.12")
def test_an_interpreter_is_made_just_as_the_sampler_looks(tmp_path):
    # The sampler counted the interpreters and then took the stacks, and the program could
    # make one in between. Here the sampler's thread pauses after each of its instructions,
    # which aborted Python 3.12 to 3.14 within a second or two.
    done, _ = run_script(tmp_path, INTERPRETERS_AT_ANY_MOMENT, WHYKILLED_STACK_INTERVAL="0.001")
    assert done.returncode == 0 and done.stdout == "done True\n", done.stderr


@pytest.mark.skipif(
    sys.version_info >= (3, 15), reason="Python 3.15 only shows an interpreter its own threads"
)
def test_the_record_says_that_other_interpreters_stopped_the_stacks(tmp_path):
    done, run_dir = run_script(tmp_path, INTERPRETERS, "leave")
    assert done.stdout == "done\n", done.stderr
    rec = next(iter(load_record(run_dir).py.values()))
    since, reason = rec.blind
    assert reason == "interpreters"
    assert all(s.t <= since for s in rec.samples)
    # On Python 3.12 the import at the start of the program is reason enough.
    assert rec.samples or sys.version_info[:2] == (3, 12)


WITHOUT_GIL = """
import os, sys

sys._is_gil_enabled = lambda: False  # an ordinary build that claims to have no lock
sys.path.insert(0, sys.argv[1])
os.environ["WHYKILLED_RUN_DIR"] = sys.argv[2]
sys.modules.pop("sitecustomize", None)  # some Pythons, such as Homebrew's, have one
import sitecustomize

pid = os.fork()
if pid == 0:
    raise SystemExit
os.waitpid(pid, 0)
print(len(sys.modules["_whykilled_hook"]._STATE["sampler"].threads))
"""


def test_without_the_gil_no_stacks_are_taken(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    script = tmp_path / "job.py"
    script.write_text(WITHOUT_GIL)
    env = hook_env(run_dir, PYTHONPATH="")
    del env["WHYKILLED_RUN_DIR"]
    done = subprocess.run(
        [sys.executable, str(script), HOOK_DIR, str(run_dir)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.stdout == "0\n" and done.stderr == ""
    records = load_record(run_dir).py.values()
    assert len(records) == 2
    for rec in records:
        assert rec.blind[1] == "no-gil" and rec.samples == [] and rec.exit_t is not None


@crashes
def test_a_crash_leaves_its_python_stack_in_the_record(tmp_path):
    source = """
import os, signal

def crash_here():
    os.kill(os.getpid(), signal.SIGSEGV)

crash_here()
"""
    done, run_dir = run_script(tmp_path, source, WHYKILLED_FAULTHANDLER="1")
    assert done.returncode == -signal.SIGSEGV
    faults = load_record(run_dir).faults
    assert len(faults) == 1
    text = next(iter(faults.values()))
    assert "Segmentation fault" in text and "crash_here" in text


@pytest.mark.skipif(sys.platform != "linux", reason="macOS does not count threads")
@pytest.mark.skipif(os.getuid() == 0, reason="root may start any number of threads")
@crashes
def test_a_crash_is_noted_where_no_more_threads_are_allowed(tmp_path):
    source = """
import os, resource, signal, sys, _thread

if len(sys.argv) == 1:
    resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
    os.execv(sys.executable, [sys.executable, __file__, "again"])
try:
    _thread.start_new_thread(print, ())
except RuntimeError as exc:
    print(exc, flush=True)

def crash_here():
    os.kill(os.getpid(), signal.SIGSEGV)

crash_here()
"""
    done, run_dir = run_script(tmp_path, source, WHYKILLED_FAULTHANDLER="1")
    assert (done.returncode, done.stdout) == (-signal.SIGSEGV, "can't start new thread\n"), done
    (text,) = load_record(run_dir).faults.values()
    assert "crash_here" in text


@pytest.mark.skipif(sys.platform != "linux", reason="macOS has room for that")
def test_a_program_that_uses_up_its_stack_leaves_no_python_stack_of_that(tmp_path):
    done, run_dir = run_script(tmp_path, USES_UP_ITS_STACK, WHYKILLED_FAULTHANDLER="1")
    assert (done.returncode, done.stderr) == (-signal.SIGSEGV, ""), done
    record = load_record(run_dir)
    assert record.faults == {} and record.watched == {int(done.stdout)}


@crashes
def test_a_crash_is_logged_where_the_program_wants_it(tmp_path):
    source = """
import faulthandler, os, signal, sys

faulthandler.enable(file=open(sys.argv[1], "w"))
pid = os.fork()
if pid == 0:
    os.kill(os.getpid(), signal.SIGSEGV)
print(os.waitpid(pid, 0)[1] & 0x7F)
"""
    log = tmp_path / "crash.log"
    done, run_dir = run_script(tmp_path, source, str(log), WHYKILLED_FAULTHANDLER="1")
    assert done.stdout == f"{signal.SIGSEGV:d}\n", done
    assert "Segmentation fault" in log.read_text()
    assert load_record(run_dir).faults == {}
