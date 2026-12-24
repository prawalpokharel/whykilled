"""Runs in real Linux containers. Skipped when no Docker daemon answers.

pytest -m docker         only these
pytest -m "not docker"   everything else
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import pytest

from conftest import USES_UP_ITS_STACK, external_kill

pytestmark = pytest.mark.docker

ROOT = Path(__file__).resolve().parent.parent
IMAGE = "whykilled-dev"
MARK = "___REPORT___"
# Run the job under whykilled, then print the JSON report, and keep the job's exit code.
THEN_REPORT = f'; code=$?; echo {MARK}; whykilled why --json; exit "$code"'


def docker(*args: str, timeout: float = 900, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, **kwargs
    )


@pytest.fixture(scope="session")
def image() -> str:
    if shutil.which("docker") is None:
        pytest.skip("the docker command is not installed")
    try:
        info = docker("info", "--format", "{{.ServerVersion}}", timeout=120)
    except subprocess.TimeoutExpired:
        pytest.skip("the Docker daemon did not answer")
    if info.returncode != 0:
        pytest.skip("the Docker daemon is not running")
    built = docker("build", "-q", "-t", IMAGE, "--target", "runtime", str(ROOT), timeout=1800)
    if built.returncode != 0:
        pytest.fail("docker build failed:\n" + built.stderr[-2000:])
    return IMAGE


@pytest.fixture
def name():
    container = f"whykilled-test-{uuid.uuid4().hex[:10]}"
    yield container
    docker("rm", "-f", container, timeout=120)


def report_of(output: str) -> dict:
    assert MARK in output, output[-2000:]
    return json.loads(output.split(MARK, 1)[1])


def test_oom_kill_in_a_container_limited_to_256_mib(image):
    done = docker(
        "run",
        "--rm",
        "--memory=256m",
        "--memory-swap=256m",
        image,
        "sh",
        "-c",
        "whykilled run -- python leak.py 16 0.1 2048" + THEN_REPORT,
    )
    assert done.returncode == 137, done.stderr[-2000:]
    assert "Likely cause: cgroup out-of-memory kill  [confidence: high]" in done.stderr
    assert "holding 16 MiB" in done.stdout
    report = report_of(done.stdout)
    assert report["cause"] == "oom-cgroup" and report["confidence"] == "high"
    assert report["facts"]["limit"] == 256 << 20 and report["facts"]["signal"] == "SIGKILL"
    evidence = "\n".join(report["evidence"])
    assert "oom_kill rose from 0 to 1" in evidence
    assert "is 256.0 MiB" in evidence
    frames = [frame["func"] for frame in report["stack"]["frames"]]
    assert frames[:2] == ["<module>", "train"] and report["stack"]["frames"][0]["file"].endswith(
        "leak.py"
    )
    assert report["output"]["stdout"][-1].startswith("holding ")


FILLS_THE_DISK = """
import os, sys, time

def save(path):
    with open(path, "wb", buffering=0) as fh:
        while True:
            fh.write(bytes(4096))

time.sleep(1)
try:
    save("/records/checkpoint")
except OSError:
    if sys.argv[1] == "dies":
        raise
os.kill(os.getpid(), 9)
"""


@pytest.mark.parametrize("what", ["dies", "is killed"])
def test_a_job_that_fills_the_disk_of_its_record(image, what):
    done = docker(
        "run",
        "--rm",
        "--tmpfs=/records:size=1m",
        "--env=WHYKILLED_DIR=/records",
        image,
        "sh",
        "-c",
        f"whykilled run -- python -c '{FILLS_THE_DISK}' '{what}'" + THEN_REPORT,
    )
    report = report_of(done.stdout)
    if what == "dies":
        assert done.returncode == 1 and report["cause"] == "exit-code", done.stderr[-2000:]
        last = report["output"]["stderr"]
        assert last[0] == "Traceback (most recent call last):"
        assert last[-1] == "OSError: [Errno 28] No space left on device"
    else:
        assert done.returncode == 137 and report["cause"] == "sigkill", done.stderr[-2000:]
        assert "stayed at 0 from the start to after the end" in "\n".join(report["evidence"])


def test_the_exit_code_after_an_interrupt(image):
    # As process 1, whykilled cannot end by SIGINT as the command did, and leaves with 130.
    for options in ((), ("--init",)):
        done = docker("run", "--rm", *options, image, "whykilled", "run", "--", *INTERRUPTED)
        assert done.returncode == 130, done.stderr[-2000:]
        assert "ended by SIGINT" in done.stderr


INTERRUPTED = ("sh", "-c", "kill -INT $$")
FILLS_SHARED_MEMORY = """
import mmap, os, time
with open("/dev/shm/batch", "w+b") as fh:
    os.ftruncate(fh.fileno(), 48 << 20)
    with mmap.mmap(fh.fileno(), 48 << 20) as batch:
        for page in range(48 << 8):
            if page == 15 << 8:
                print("15 of 16 MiB are full", flush=True)
                time.sleep(2)
            batch[page << 12] = 1
"""


def test_shared_memory_that_runs_out(image):
    done = docker(
        "run",
        "--rm",
        "--shm-size=16m",
        image,
        "sh",
        "-c",
        f"whykilled run -- python -c '{FILLS_SHARED_MEMORY}'" + THEN_REPORT,
    )
    assert done.returncode == 128 + 7, done.stderr[-2000:]
    report = report_of(done.stdout)
    assert report["cause"] == "crash" and report["title"] == "shared memory ran out (SIGBUS)"
    assert report["confidence"] == "medium"  # this job does not say it, as PyTorch does
    assert "/dev/shm held 15.0 MiB of the 16.0 MiB that fit" in "\n".join(report["evidence"])
    assert report["crash_tracebacks"], report


ON_PYTHON_37 = """
import multiprocessing, os, signal, sys, threading, time

def load(n):
    time.sleep(0.3)
    return n * n

def crunch(seconds):
    end = time.time() + seconds
    while time.time() < end:
        pass

def train():
    with multiprocessing.Pool(2) as pool:
        print("%d.%d" % sys.version_info[:2], pool.map(load, range(4)), flush=True)
    threading.Thread(target=crunch, args=(0.3,)).start()
    for thread in threading.enumerate():
        if thread is not threading.current_thread():
            thread.join()
    crunch(1.0)
    os.kill(os.getpid(), signal.SIGKILL)

train()
"""


def test_a_job_on_a_python_that_is_too_old_for_whykilled(image):
    # The hook runs inside the job, on whatever Python the job uses.
    recipe = f"FROM {image}\nCOPY --from=python:3.7-slim /usr/local /opt/old\n"
    tag = "whykilled-python37"
    built = docker("build", "-q", "-t", tag, "-", input=recipe, timeout=1800)
    assert built.returncode == 0, built.stderr[-2000:]
    done = docker(
        "run",
        "--rm",
        "-e",
        "LD_LIBRARY_PATH=/opt/old/lib",
        tag,
        "sh",
        "-c",
        f"whykilled run -- /opt/old/bin/python3.7 -c '{ON_PYTHON_37}'" + THEN_REPORT,
    )
    assert done.returncode == 137, done.stderr[-2000:]
    assert done.stdout.startswith("3.7 [0, 1, 4, 9]\n"), done.stdout[:2000]
    report = report_of(done.stdout)
    external_kill(report)
    assert [f["func"] for f in report["stack"]["frames"]] == ["<module>", "train", "crunch"]
    # The two workers of the pool, which were forked.
    assert "+ 2 more Python processes left a stack record" in done.stderr
    # Before Python 3.10 its handlers do not run on the second stack that faulthandler needs, so
    # the main thread has that, and a crash for lack of the first one is noted.
    done = docker(
        "run",
        "--rm",
        "-i",
        "-e",
        "LD_LIBRARY_PATH=/opt/old/lib",
        tag,
        "sh",
        "-c",
        "cat > job.py; whykilled run -- /opt/old/bin/python3.7 job.py" + THEN_REPORT,
        input=USES_UP_ITS_STACK,
    )
    assert done.returncode == 139, done.stderr[-2000:]
    (text,) = report_of(done.stdout)["crash_tracebacks"].values()
    assert "Segmentation fault" in text and "job.py" in text


def test_sigkill_sent_from_outside_the_job(image, name):
    started = docker(
        "run",
        "-d",
        "--name",
        name,
        image,
        "sh",
        "-c",
        "whykilled run -- python busy.py /tmp/job.pid" + THEN_REPORT,
    )
    assert started.returncode == 0, started.stderr
    kill = "import os, signal; os.kill(int(open('/tmp/job.pid').read()), signal.SIGKILL)"
    deadline = time.monotonic() + 600
    while "step 20" not in docker("logs", name).stdout:  # running, and sampled for a while
        assert time.monotonic() < deadline, docker("logs", name).stderr
        time.sleep(0.5)
    assert docker("exec", name, "python", "-c", kill).returncode == 0
    assert docker("wait", name).stdout.strip() == "137"
    logs = docker("logs", name)
    report = report_of(logs.stdout)
    external_kill(report)  # however short of memory the Docker host was
    assert "Likely cause: SIGKILL sent by a process" in logs.stderr
    assert any("oom_kill stayed at" in item for item in report["evidence"])
    # A host short of memory, or with its swap nearly full, gets a more careful title and
    # a lower confidence, although this job holds almost none of that memory.
    aside = "job_memory" in report["facts"] or "host swap was" in "\n".join(report["evidence"])
    assert report["confidence"] == ("medium" if aside else "high")
    assert ("with no memory pressure" in report["title"]) is not aside
    assert [frame["func"] for frame in report["stack"]["frames"]][-1] == "crunch"


def start_with_a_volume(image: str, name: str, volume: str, script: str, shown: str) -> None:
    """Start `script` under whykilled with its records on `volume`; wait for `shown`."""
    mount = ("-v", f"{volume}:/records", "-e", "WHYKILLED_DIR=/records")
    started = docker(
        "run", "-d", "--name", name, *mount, image, "whykilled", "run", "--", "python", script
    )
    assert started.returncode == 0, started.stderr
    deadline = time.monotonic() + 600
    while shown not in docker("logs", name).stdout:
        assert time.monotonic() < deadline
        time.sleep(0.5)


def report_from_the_volume(image: str, volume: str) -> dict:
    """The report that a second container prints from the record the first one left."""
    mount = ("-v", f"{volume}:/records", "-e", "WHYKILLED_DIR=/records")
    again = docker("run", "--rm", *mount, image, "whykilled", "why", "--json")
    assert again.returncode == 0, again.stderr
    return json.loads(again.stdout)


def test_docker_stop_is_read_from_the_record_that_outlives_the_container(image, name):
    volume = f"{name}-records"
    try:
        start_with_a_volume(image, name, volume, "ignores_sigterm.py", "step 10")
        # SIGTERM to whykilled, the container's first process, and SIGKILL to everything
        # three seconds later.
        assert docker("stop", "-t", "3", name).returncode == 0
        state = docker("inspect", "-f", "{{.State.ExitCode}} {{.State.OOMKilled}}", name)
        assert state.stdout.split() == ["137", "false"]
        assert "got SIGTERM" in docker("logs", name).stdout
        report = report_from_the_volume(image, volume)
        assert report["cause"] == "term-then-kill" and report["confidence"] == "medium"
        assert report["facts"]["exit_recorded"] is False
        assert report["facts"]["stop_signal"] == "SIGTERM"
        assert 2.0 <= report["facts"]["grace"] <= 60.0  # three seconds, on an idle daemon
        assert "train" in [frame["func"] for frame in report["stack"]["frames"]]
    finally:
        docker("rm", "-f", name, timeout=120)
        docker("volume", "rm", "-f", volume, timeout=120)


def test_an_oom_kill_of_the_whole_container_is_read_from_the_record(image, name):
    # With this setting, which the kubelet makes on cgroup v2, whykilled goes with the job.
    volume = f"{name}-records"
    group = "echo 1 > /sys/fs/cgroup/memory.oom.group"
    job = f"{group} && exec whykilled run -- python leak.py 16 0.1 2048"
    limits = ("--privileged", "--memory=256m", "--memory-swap=256m")
    mount = ("-v", f"{volume}:/records", "-e", "WHYKILLED_DIR=/records")
    try:
        done = docker("run", "--name", name, *limits, *mount, image, "sh", "-c", job)
        assert done.returncode == 137, done.stderr[-2000:]
        assert "holding 16 MiB" in done.stdout and "Likely cause" not in done.stderr
        # Docker's own .State.OOMKilled is no help: it is `false` after some of these kills, as
        # recorded/docker_oomkilled.log shows. Nothing else sends a SIGKILL here.
        report = report_from_the_volume(image, volume)
        # At the last sample the job was at its limit, or it took the rest in one go after that.
        assert report["cause"] in ("oom-cgroup", "vanished"), report["summary"]
        assert "no memory pressure" not in report["title"]
        assert any("memory.oom.group is 1" in item for item in report["evidence"])
        assert "load_batch" in [frame["func"] for frame in report["stack"]["frames"]]
    finally:
        docker("rm", "-f", name, timeout=120)
        docker("volume", "rm", "-f", volume, timeout=120)


def test_docker_kill_is_read_from_the_record_that_outlives_the_container(image, name):
    volume = f"{name}-records"
    try:
        start_with_a_volume(image, name, volume, "busy.py", "step 20")
        # From a second container nothing of the job can be seen but that the record grows.
        report = report_from_the_volume(image, volume)
        assert report["cause"] == "running", report["summary"]
        assert report["facts"]["place"] == "another container"
        # SIGKILL to whykilled, the container's first process. The kernel then kills every
        # other process of the container, so nothing is left to write an exit entry.
        assert docker("kill", name).returncode == 0
        state = docker("inspect", "-f", "{{.State.ExitCode}} {{.State.OOMKilled}}", name)
        assert state.stdout.split() == ["137", "false"]
        report = report_from_the_volume(image, volume)
        # A kill of the whole container for memory fits the record too when memory was short, or
        # when the kernel has killed something else on this machine for memory since.
        signs = ("at the last sample", "/proc/vmstat oom_kill has risen")
        maybe = any(item.startswith(signs) for item in report["evidence"])
        assert report["cause"] == "vanished"
        assert report["confidence"] == ("low" if maybe else "medium")
        assert report["facts"]["exit_recorded"] is False
        assert "the record stops" in report["headline"]
        assert any("oom_kill stayed at" in item for item in report["evidence"])
        assert "work" in [frame["func"] for frame in report["stack"]["frames"]]
    finally:
        docker("rm", "-f", name, timeout=120)
        docker("volume", "rm", "-f", volume, timeout=120)
