"""Folders that are not whykilled's, records that are damaged or hostile, folders that
cannot be written, bad option values and a GPU tool that fails."""

from __future__ import annotations

import json
import os
import resource
import shutil
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import cli, run_cli, why_json
from whykilled.record import RUNS, is_record_dir, is_run_dir, list_runs, load_record
from whykilled.supervisor import HOOK_DIR

PY = sys.executable
ROOT = os.geteuid() == 0  # permission bits do not stop root


# ---------------------------------------------------------- folders that are not runs


def test_folders_that_whykilled_did_not_make_survive_keep_and_are_not_listed(base):
    runs = base / RUNS
    runs.mkdir()
    foreign = {
        "checkpoints": None,  # a folder of the user's own
        "20240101-000000-000-1": None,  # named like a run, with no meta.json
        "20240101-000000-000-2": {"id": "20240101-000000-000-2"},  # another tool's meta.json
        "20240101-000000-000-3": {"format": 1, "whykilled": "0.1", "id": "something-else"},
    }
    for name, meta in foreign.items():
        (runs / name).mkdir()
        (runs / name / "keep.txt").write_text("mine")
        if meta is not None:
            (runs / name / "meta.json").write_text(json.dumps(meta))
    elsewhere = base / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "keep.txt").write_text("mine")
    (runs / "20240101-000000-000-4").symlink_to(elsewhere)  # a link named like a run
    tensorboard = base / "runs" / "20240101-000000-000-5"  # a `runs` folder of another tool
    tensorboard.mkdir(parents=True)
    (tensorboard / "keep.txt").write_text("mine")

    for _ in range(3):
        assert run_cli("run", "--keep", "1", "--", "true", base=base).returncode == 0

    for name in foreign:
        assert (runs / name / "keep.txt").read_text() == "mine"
    assert (runs / "20240101-000000-000-4").is_symlink()
    assert (elsewhere / "keep.txt").read_text() == "mine"
    assert (tensorboard / "keep.txt").read_text() == "mine"
    ours = list_runs(base)
    assert len(ours) == 1 and is_run_dir(ours[0])
    listing = run_cli("list", base=base).stdout.splitlines()[1:]
    assert [line.split()[0] for line in listing] == [ours[0].name]
    assert why_json(base)["run"] == ours[0].name


def test_why_refuses_a_folder_that_is_not_a_record(base, tmp_path):
    folder = tmp_path / "photos"
    folder.mkdir()
    done = run_cli("why", str(folder), base=base)
    assert done.returncode == 1
    assert done.stderr.strip() == (
        f"whykilled: {folder} is not a record that whykilled wrote "
        "(it has no meta.json from whykilled)"
    )
    # A record copied elsewhere under another name is still one.
    run_cli("run", "--", "sh", "-c", "exit 4", base=base)
    copy = tmp_path / "attached-to-a-bug-report"
    shutil.copytree(list_runs(base)[-1], copy)
    assert is_record_dir(copy) and not is_run_dir(copy)
    assert why_json(base, str(copy))["facts"]["exit_code"] == 4


# --------------------------------------------------------------- damaged records

JOB = """
import os, threading, time
threading.current_thread().name = "\\x1b]0;window title\\x07\\x1b[2Jcleared"
print("\\x1b[31mred\\x1b[0m and a bell\\x07", flush=True)
def stuck():
    time.sleep(0.6)
    os.kill(os.getpid(), 9)
stuck()
"""


@pytest.fixture(scope="module")
def good_record(tmp_path_factory) -> Path:
    base = tmp_path_factory.mktemp("good")
    job = tmp_path_factory.mktemp("job") / "job.py"
    job.write_text(JOB)
    done = run_cli("run", "-q", "--", PY, str(job), base=base)
    assert done.returncode == 137, done.stderr
    return list_runs(base)[-1]


def _lines(path: Path, change) -> None:
    lines = path.read_text().splitlines()
    path.write_text("\n".join(change(lines)) + "\n")


def _events(change):
    def apply(run: Path) -> None:
        _lines(run / "events.jsonl", lambda ls: [json.dumps(change(json.loads(x))) for x in ls])

    return apply


def _exit(**fields):
    return _events(lambda ev: {**ev, **fields} if ev.get("k") == "exit" else ev)


def _meta(**fields):
    def apply(run: Path) -> None:
        meta = json.loads((run / "meta.json").read_text())
        meta.update(fields)
        (run / "meta.json").write_text(json.dumps(meta))

    return apply


def _deep(run: Path) -> None:
    with open(run / "events.jsonl", "a") as fh:
        fh.write("[" * 100_000 + "]" * 100_000 + "\n")


def _stack_file(run: Path) -> Path:
    return sorted(run.glob("py-*"))[0]


def _py_header(**fields):
    def apply(run: Path) -> None:
        path = _stack_file(run)
        _lines(path, lambda ls: ["H " + json.dumps({**json.loads(ls[0][2:]), **fields}), *ls[1:]])

    return apply


def _py_names(run: Path) -> None:
    def change(line: str) -> str:
        if not line.startswith("C "):
            return line
        index = json.loads(line[2:])[0]
        return "C " + json.dumps([index, "\x1b[31mred.py", "\x1b[2Jfunc\nsecond line", 1])

    _lines(_stack_file(run), lambda ls: [change(x) for x in ls])


def _output_seq(run: Path) -> None:
    _lines(run / "output.0.jsonl", lambda ls: [json.dumps({"seq": "a"}), *ls[1:]])
    (run / "output.1.jsonl").write_text(json.dumps({"seq": 1}) + "\n")


def _samples(change):
    def apply(run: Path) -> None:
        _lines(run / "samples.jsonl", lambda ls: [json.dumps(change(json.loads(x))) for x in ls])

    return apply


DAMAGE = {
    "unchanged": lambda run: None,
    "exit signal of the wrong type": _exit(signal="9x"),
    "exit time of the wrong type": _exit(t="late"),
    "exit code of the wrong type": _exit(code="x", signal=None),
    "an event nested 100000 deep": _deep,
    "start time far in the future": _meta(started=1e300),
    "start time not a number": _meta(started=float("nan")),
    "command not a list": _meta(argv=5),
    "command with escapes and a newline": _meta(argv=["\x1b[2Jpython", "a\nb"]),
    "spawn pid of the wrong type": _events(lambda ev: {**ev, "pid": "abc"}),
    "sample times of the wrong type": _samples(lambda s: {**s, "t": "x"}),
    "sample numbers out of range": _samples(lambda s: {**s, "mem": 1e400, "rss": True}),
    "output sequence numbers of mixed types": _output_seq,
    "stack header sequence of the wrong type": _py_header(seq="x"),
    "stack header command not a list": _py_header(argv=5),
    "escapes in code names": _py_names,
}


@pytest.mark.parametrize("damage", list(DAMAGE))
@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
def test_a_damaged_record_gives_a_report_or_one_line_and_never_escapes(
    good_record, tmp_path, base, damage, as_json
):
    run = tmp_path / good_record.name
    shutil.copytree(good_record, run)
    DAMAGE[damage](run)
    done = run_cli("why", str(run), *(["--json"] if as_json else []), base=base)
    assert "Traceback" not in done.stderr
    assert done.returncode in (0, 1), done.stderr
    if done.returncode == 1:
        assert len(done.stderr.splitlines()) == 1 and done.stderr.startswith("whykilled: ")
    for text in (done.stdout, done.stderr):
        assert not any(c in text for c in "\x1b\x07\x9b"), text[-2000:]
    if as_json and done.returncode == 0:
        json.loads(done.stdout)


def test_a_record_that_cannot_be_read_is_one_line_in_why_and_a_row_in_list(good_record, base):
    if ROOT:
        pytest.skip("root reads files whatever their permission bits")
    runs = base / RUNS
    runs.mkdir()
    run = runs / good_record.name
    shutil.copytree(good_record, run)
    os.chmod(run / "events.jsonl", 0)
    try:
        done = run_cli("why", base=base)
        assert done.returncode == 1 and "Traceback" not in done.stderr
        assert done.stderr.startswith(f"whykilled: cannot read the record in {run}: ")
        assert len(done.stderr.splitlines()) == 1
        listing = run_cli("list", base=base)
        assert listing.returncode == 0
        assert listing.stdout.splitlines()[1].split()[:4] == [run.name, "?", "?", "unreadable"]
    finally:
        os.chmod(run / "events.jsonl", 0o600)


# ------------------------------------------------------- folders that cannot be written


@pytest.mark.skipif(ROOT, reason="root writes whatever the permission bits")
def test_an_unwritable_record_folder_falls_back_to_the_temp_folder(base, tmp_path):
    temp = tmp_path / "temp"
    temp.mkdir()
    os.chmod(base, 0o500)
    try:
        done = run_cli(
            "run", "--", "sh", "-c", "echo hi; exit 3", base=base, env={"TMPDIR": str(temp)}
        )
        assert done.returncode == 3 and done.stdout == "hi\n"
        fallback = temp / f"whykilled-{os.getuid()}"
        assert f"whykilled: cannot write a record under {base} (" in done.stderr
        assert f"Writing it under {fallback}." in done.stderr
        assert stat.S_IMODE(fallback.stat().st_mode) == 0o700
        runs = list_runs(fallback)
        assert len(runs) == 1 and load_record(runs[0]).exit["code"] == 3
        # `why` and `list` find it from the usual folder too.
        env = {"TMPDIR": str(temp)}
        report = run_cli("why", "--json", base=base, env=env)
        assert json.loads(report.stdout)["run"] == runs[0].name
        listing = run_cli("list", base=base, env=env).stdout
        assert runs[0].name in listing
    finally:
        os.chmod(base, 0o700)


@pytest.mark.skipif(ROOT, reason="root writes whatever the permission bits")
def test_with_nowhere_to_write_the_command_runs_without_a_record(base, tmp_path):
    temp = tmp_path / "temp"
    temp.mkdir()
    os.chmod(base, 0o500)
    os.chmod(temp, 0o500)
    try:
        done = run_cli(
            "run", "--", "sh", "-c", "echo hi; exit 3", base=base, env={"TMPDIR": str(temp)}
        )
        assert done.returncode == 3 and done.stdout == "hi\n"
        assert "Running the command without a record." in done.stderr
        assert len(done.stderr.splitlines()) == 1
        missing = run_cli(
            "run", "--", "no-such-command-anywhere", base=base, env={"TMPDIR": str(temp)}
        )
        assert missing.returncode == 127
    finally:
        os.chmod(temp, 0o700)
        os.chmod(base, 0o700)


@pytest.mark.skipif(ROOT, reason="root owns every folder it makes")
def test_a_fallback_folder_that_others_can_write_is_not_used(base, tmp_path):
    temp = tmp_path / "temp"
    (temp / f"whykilled-{os.getuid()}").mkdir(parents=True)
    os.chmod(temp / f"whykilled-{os.getuid()}", 0o777)
    os.chmod(base, 0o500)
    try:
        done = run_cli("run", "--", "true", base=base, env={"TMPDIR": str(temp)})
        assert done.returncode == 0
        assert "Running the command without a record." in done.stderr
        assert list_runs(temp / f"whykilled-{os.getuid()}") == []
    finally:
        os.chmod(base, 0o700)


# ----------------------------------------------------- output that cannot be written

WRITES_A_RESULT = """
import sys
for number in range(20000):
    print("line %06d" % number)
with open(sys.argv[1], "w") as fh:
    fh.write("result")
sys.exit(int(sys.argv[2]))
"""


@pytest.mark.parametrize(("code", "quiet"), [(0, False), (7, False), (0, True), (7, True)])
def test_output_over_the_file_size_limit_does_not_end_the_job(base, tmp_path, code, quiet):
    # The same error as a full disk gives (ENOSPC), with a limit that a test can set. Without
    # whykilled the command would have got it, and Python exits with 120 for that. So a
    # script that goes on when its command succeeded must not be told that all is well.
    limit = 100 * 1024
    job, result, log = tmp_path / "job.py", tmp_path / "result", tmp_path / "log"
    job.write_text(WRITES_A_RESULT)
    with open(log, "wb") as out:
        done = subprocess.run(
            cli("run", *(["-q"] if quiet else []), "--", PY, str(job), str(result), str(code)),
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
            preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit)),
        )
    assert done.returncode == (code or 125)
    assert result.read_text() == "result"
    assert log.stat().st_size == limit
    lost = 20000 * 12 - limit
    line = f"{lost / 1024:.1f} KiB of the command's stdout could not be written: File too large"
    assert done.stderr.count(line) == 1, done.stderr
    told = "whykilled: the command exited with code 0; whykilled exits with 125 because of the lost"
    assert (told in done.stderr) == (code == 0)
    assert ("Nothing killed it" in done.stderr) == (code == 7 and not quiet)
    assert line in why_json(base)["evidence"]
    assert line in " ".join(run_cli("why", base=base).stdout.split())


@pytest.mark.parametrize("limit", [5, 8, 12, 16, 20])
def test_a_command_runs_where_hardly_any_file_can_be_open(base, limit):
    # With so few, whykilled cannot write a record, and that is no reason to stop the job.
    done = subprocess.run(
        ["sh", "-c", f'ulimit -n {limit} && exec "$@"', "sh", *cli("run", "--", "sh", "-c")]
        + ["echo ran; exit 7"],
        env=dict(os.environ, WHYKILLED_DIR=str(base)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 7 and done.stdout == "ran\n", done.stderr
    assert "Running the command without a record." in done.stderr
    assert "Traceback" not in done.stderr and not list_runs(base)


# --------------------------------------------------- unusual places and commands

NO_CURRENT_DIRECTORY = """
import os, pathlib, sys
from whykilled import cli

def deleted():
    raise FileNotFoundError(2, "No such file or directory")

os.getcwd = deleted
if hasattr(pathlib, "_NormalAccessor"):  # Python 3.10 has a reference of its own
    pathlib._NormalAccessor.getcwd = staticmethod(deleted)
sys.exit(cli.main(sys.argv[1:]))
"""


def test_a_working_directory_that_no_longer_exists(base, tmp_path):
    wrapper = tmp_path / "wrapper.py"
    wrapper.write_text(NO_CURRENT_DIRECTORY)

    def run(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [PY, str(wrapper), *args],
            cwd=str(tmp_path),
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )

    done = run("run", "--", "sh", "-c", "echo hi; exit 3")
    assert (done.returncode, done.stdout) == (3, "hi\n"), done.stderr
    assert "cwd" not in load_record(list_runs(base)[-1]).meta
    assert run("why").returncode == 0
    # A relative folder has no meaning there: the record goes to the temporary folder.
    done = run("run", "--dir", "relative", "--", "true")
    assert done.returncode == 0 and "Writing it under " in done.stderr
    assert len(done.stderr.splitlines()) == 1
    refused = run("why", "--dir", "relative")
    assert refused.returncode == 1 and "Traceback" not in refused.stderr
    assert len(refused.stderr.splitlines()) == 1
    assert not (tmp_path / "relative").exists()


def test_a_relative_record_folder_and_a_job_that_changes_directory(base, tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    worker = "import time; time.sleep(0.5)"
    code = (
        "import os, subprocess, sys, time\n"
        f"os.chdir({str(elsewhere)!r})\n"
        "time.sleep(0.5)\n"
        f"subprocess.run([sys.executable, '-c', {worker!r}])\n"
        "sys.exit(3)\n"
    )
    done = run_cli("run", "--dir", "here", "--", PY, "-c", code, base=base, cwd=str(tmp_path))
    assert done.returncode == 3, done.stderr
    (run,) = list_runs(tmp_path / "here")
    rec = load_record(run)
    assert len(rec.py) == 2 and all(py.samples for py in rec.py.values())
    assert list(elsewhere.iterdir()) == []


def test_a_record_folder_with_a_colon_in_its_path_gives_no_stacks_and_says_so(tmp_path):
    base = tmp_path / "exp:3"
    source = (
        "import os, signal, time\n"
        "print(os.environ.get('PYTHONPATH'), os.environ.get('WHYKILLED_RUN_DIR'), flush=True)\n"
        "time.sleep(0.3)\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n"
    )
    done = run_cli("run", "--", sys.executable, "-c", source, base=base)
    assert done.returncode == 137 and done.stdout == "None None\n"  # nothing for half a path
    warning, _, report = done.stderr.partition("\n")
    assert warning.startswith("whykilled: no Python stacks for this run: the path of its record")
    assert "has a colon in it" in warning and "--dir chooses another one" in warning
    assert "the path of the record had a colon in it" in " ".join(report.split())
    why = run_cli("why", base=base)
    assert why.returncode == 0 and "had a colon in it" in " ".join(why.stdout.split())
    off = ("--stack-interval", "0", "--no-faulthandler")
    done = run_cli("run", *off, "--", "true", base=base)
    assert (done.returncode, done.stderr) == (0, "")  # there is nothing to miss


def test_a_pythonpath_that_is_meant_for_another_python(base, tmp_path):
    # With -E whykilled does without it, and the job gets it all the same.
    old = tmp_path / "python2" / "json.py"
    old.parent.mkdir()
    old.write_text("print 'for Python 2'\n")
    env = {**os.environ, "WHYKILLED_DIR": str(base), "PYTHONPATH": str(old.parent)}
    show = "import os; print(os.environ['PYTHONPATH'].split(os.pathsep)[-1])"
    done = subprocess.run(
        [PY, "-E", "-m", "whykilled", "run", "--", PY, "-c", show],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (done.returncode, done.stdout, done.stderr) == (0, f"{old.parent}\n", "")


def test_a_script_without_an_interpreter_line_runs_as_it_does_from_a_shell(base, tmp_path):
    job = tmp_path / "job"
    job.write_text('echo "got $1"\nexit 4\n')
    job.chmod(0o755)
    done = run_cli("run", "-q", "--", str(job), "this", base=base)
    assert (done.returncode, done.stdout, done.stderr) == (4, "got this\n", "")
    path = os.pathsep.join([str(tmp_path), os.environ.get("PATH", "")])
    done = run_cli("run", "-q", "--", "job", "that", base=base, env={"PATH": path})
    assert (done.returncode, done.stdout, done.stderr) == (4, "got that\n", "")
    job.write_bytes(b"\x7fELF\0\0 for another kind of machine")
    done = run_cli("run", "--", str(job), base=base)
    assert done.returncode == 126 and "cannot run" in done.stderr


@pytest.mark.skipif(ROOT, reason="root may read everything")
def test_records_that_belong_to_another_user_are_named(base):
    # A container that runs as root leaves such records in a folder that the host shares.
    # Permission bits stand in for the other user here.
    for _ in range(3):
        assert run_cli("run", "-q", "--", "true", base=base).returncode == 0
        time.sleep(0.01)  # run ids are told apart by the millisecond and the pid
    old, new, newest = list_runs(base)
    hint = "(only root and the user who started a run can)"
    try:
        newest.chmod(0)
        done = run_cli("why", base=base)
        assert done.returncode == 0 and new.name in done.stdout
        said = f"whykilled: not the latest run: no permission to read {newest} {hint}\n"
        assert done.stderr == said
        assert run_cli("why", new.name, base=base).stderr == ""  # asked for this very run
        for ref in (newest.name, str(newest)):
            done = run_cli("why", ref, base=base)
            assert (done.returncode, done.stdout) == (1, "")
            assert done.stderr == f"whykilled: no permission to read {newest} {hint}\n"
        done = run_cli("list", base=base)
        assert done.returncode == 0 and old.name in done.stdout and new.name in done.stdout
        assert done.stderr == f"whykilled: no permission to read {newest} {hint}\n"

        old.chmod(0)
        new.chmod(0)
        for command in ("why", "list"):
            done = run_cli(command, base=base)
            assert (done.returncode, done.stdout) == (1, "")
            assert done.stderr == f"whykilled: no permission to read 3 runs under {base} {hint}\n"

        (base / RUNS).chmod(0)
        for command in ("why", "list"):
            done = run_cli(command, base=base)
            assert (done.returncode, done.stdout) == (1, "")
            assert done.stderr == f"whykilled: no permission to read {base / RUNS} {hint}\n"
    finally:
        for path in (base / RUNS, old, new, newest):
            path.chmod(0o700)


WRITES_TO_CLOSED_STREAMS = """
import os, sys

found = []
for fd in (0, 1, 2):
    try:
        if fd:
            os.write(fd, b"to stream %d\\n" % fd)
        else:
            os.fstat(fd)
        found.append("yes")
    except OSError:
        found.append("no")
with open(sys.argv[1], "w") as fh:
    fh.write(" ".join(found))
sys.exit(5)
"""


# libffi keeps its own library file open on some systems (Ubuntu 26.04), from the moment that
# ctypes is imported. Here something does the same everywhere.
BESIDE_A_LIBRARY_THAT_KEEPS_A_FILE = """
import os, sys
os.open(sys.executable, os.O_RDONLY)
from whykilled.cli import main
sys.exit(main(sys.argv[1:]))
"""


@pytest.mark.parametrize("library", [False, True])
@pytest.mark.parametrize("closed", [(0,), (1,), (2,), (1, 2), (0, 1, 2)])
def test_standard_streams_that_are_closed_stay_out_of_the_record(base, tmp_path, closed, library):
    # As with `>&-`. A file that whykilled or its hook opened would get the number that is
    # free, and what is meant for stdout would end up in the record.
    result = tmp_path / "result"
    job = tmp_path / "job.py"
    job.write_text(WRITES_TO_CLOSED_STREAMS)

    def close() -> None:
        for fd in closed:
            os.close(fd)

    def outcome(*command: str) -> str:
        done = subprocess.run(
            [*command, PY, str(job), str(result)],
            env=dict(os.environ, WHYKILLED_DIR=str(base)),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=60,
            preexec_fn=close,
        )
        assert done.returncode == 5
        return result.read_text()

    expected = " ".join("no" if fd in closed else "yes" for fd in (0, 1, 2))
    assert outcome() == expected
    whykilled = [PY, "-c", BESIDE_A_LIBRARY_THAT_KEEPS_A_FILE] if library else cli()
    assert outcome(*whykilled, "run", "--") == expected
    run = list_runs(base)[-1]
    for path in run.iterdir():
        if path.is_file() and not path.name.startswith("output."):
            assert "to stream" not in path.read_text(), path.name
    capture = load_record(run).meta["capture"]
    assert [capture[name] == "closed" for name in ("stdout", "stderr")] == [
        1 in closed,
        2 in closed,
    ]


# ----------------------------------------------------------------------- option values


@pytest.mark.parametrize(
    "args",
    [
        ("--interval", "nan"),
        ("--interval", "inf"),
        ("--interval", "0"),
        ("--interval", "-1"),
        ("--interval", "0.01"),
        ("--interval", "4000"),
        ("--stack-interval", "nan"),
        ("--stack-interval", "-1"),
        ("--stack-interval", "0.0001"),
        ("--stack-interval", "inf"),
        ("--keep", "0"),
        ("--keep", "-3"),
    ],
)
def test_option_values_out_of_range_are_refused_before_anything_runs(base, args):
    started = time.monotonic()
    done = run_cli("run", *args, "--", "true", base=base, timeout=30)
    assert done.returncode == 2, done.stderr
    assert args[0] in done.stderr and "Traceback" not in done.stderr
    assert list_runs(base) == []
    assert time.monotonic() - started < 25


def test_lines_option(base):
    run_cli("run", "--", "sh", "-c", "echo one; echo two; exit 1", base=base)
    assert run_cli("why", "--lines", "-1", base=base).returncode == 2
    none = run_cli("why", "--lines", "0", base=base)
    assert none.returncode == 0 and "| one" not in none.stdout and "| two" not in none.stdout
    assert why_json(base)["output"]["stdout"] == ["one", "two"]
    assert why_json(base, "--lines", "0")["output"]["stdout"] == []
    one = run_cli("why", "--lines", "1", base=base).stdout
    assert "| two" in one and "| one" not in one


# ------------------------------------------------------------------------------ GPU


def test_an_nvidia_smi_that_fails_is_named_in_the_report(base, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "nvidia-smi"
    ran = tmp_path / "ran"
    fake.write_text(
        "#!/bin/sh\n"
        'echo "NVIDIA-SMI has failed because it couldn\'t communicate with the driver." >&2\n'
        f"touch {ran}\n"
        "exit 9\n"
    )
    fake.chmod(0o755)
    path = os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")])
    job = f"until [ -e {ran} ]; do sleep 0.1; done; sleep 1; kill -9 $$"
    done = run_cli("run", "--", "sh", "-c", job, base=base, env={"PATH": path})
    assert done.returncode == 137
    report = why_json(base)
    gpu = [item for item in report["not_observable"] if item.startswith("GPU memory")]
    assert gpu == [
        "GPU memory: nvidia-smi exited with code 9: NVIDIA-SMI has failed because it "
        "couldn't communicate with the driver."
    ]
    off = run_cli("run", "--no-gpu", "--", "sh", "-c", "kill -9 $$", base=base, env={"PATH": path})
    assert off.returncode == 137
    assert "GPU memory: turned off with --no-gpu" in why_json(base)["not_observable"]


def test_an_nvidia_smi_that_does_not_end_does_not_hold_up_the_end(base, tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "nvidia-smi"
    fake.write_text('#!/bin/sh\ntrap "" TERM\nwhile :; do sleep 1; done\n')
    fake.chmod(0o755)
    path = os.pathsep.join([str(bin_dir), os.environ.get("PATH", "")])
    job = "echo hi; kill -9 $$"
    done = run_cli("run", "--", "sh", "-c", job, base=base, env={"PATH": path})
    assert (done.returncode, done.stdout) == (137, "hi\n")
    unseen = why_json(base)["not_observable"]
    assert "GPU memory: the command ended before nvidia-smi gave a reading" in unseen


# ------------------------------------------------------- jobs that start many processes

SHORT_LIVED = """
import os, time

def child(seconds):
    pid = os.fork()
    if pid == 0:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            sum(range(1000))
        os._exit(0)
    os.waitpid(pid, 0)

child(1.0)  # long enough for samples
for _ in range(100):
    child(0)
time.sleep(2.5)
"""


def test_processes_that_left_no_stack_do_not_fill_the_record(base, tmp_path):
    job = tmp_path / "job.py"
    job.write_text(SHORT_LIVED)
    done = run_cli("run", "--", PY, str(job), base=base, timeout=300)
    assert done.returncode == 0, done.stderr
    run = list_runs(base)[-1]
    record = load_record(run)
    by_start = sorted(record.py.values(), key=lambda python: python.started)
    # The first child has stacks, and it is kept although it ended before all the others.
    assert by_start[0].pid == record.child_pid and by_start[1].samples
    sampled = sum(bool(python.samples) for python in by_start)
    files = [name for name in os.listdir(run) if name.startswith(("py-", "fault-"))]
    assert len(by_start) <= sampled + 32 and len(files) <= 3 * len(by_start), len(by_start)


# ------------------------------------------------------------------ end-of-run report


def test_the_report_at_the_end_shows_the_last_lines_of_output(base):
    command = "for i in 1 2 3 4 5 6 7; do echo line $i; done; kill -9 $$"
    done = run_cli("run", "--", "sh", "-c", command, base=base)
    assert done.returncode == 137
    report = done.stderr
    assert "  | line 7" in report and "  | line 3" in report and "  | line 2" not in report
    assert report.rstrip().endswith("add `--lines N` for more output.")


# ------------------------------------------------------------------------- hook copy


SHOWS_THE_HOOK = """
import os, sys
folder = sys.modules["_whykilled_hook"]._STATE["home"]
print("hook", folder)
print("bytecode", *os.listdir(os.path.join(folder, "__pycache__")))
"""


def test_bytecode_of_the_hook_goes_into_the_record_and_not_the_install(base):
    before = {p.name: p.stat().st_mtime_ns for p in Path(HOOK_DIR).glob("__pycache__/*")}
    # The job may write bytecode, whykilled itself may not (-B): from a checkout, it would
    # write its own next to the sources.
    env = dict(os.environ, WHYKILLED_DIR=str(base), PYTHONDONTWRITEBYTECODE="")
    env.pop("PYTHONPATH", None)
    command = [sys.executable, "-B", "-m", "whykilled", "run", "--", PY, "-c", SHOWS_THE_HOOK]
    done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0
    shown = dict(line.split(" ", 1) for line in done.stdout.splitlines())
    copy = list_runs(base)[-1] / "whykilled-hook"
    assert shown["hook"] == str(copy)
    assert f"sitecustomize.{sys.implementation.cache_tag}.pyc" in shown["bytecode"].split()
    assert not copy.exists()  # nothing loads it any more once the run is over
    after = {p.name: p.stat().st_mtime_ns for p in Path(HOOK_DIR).glob("__pycache__/*")}
    assert after == before


def test_the_job_loads_the_bytecode_compiled_at_install_time(base):
    tag = sys.implementation.cache_tag
    if not (Path(HOOK_DIR) / "__pycache__" / f"sitecustomize.{tag}.pyc").exists():
        pytest.skip("this install has no bytecode of the hook")
    done = run_cli("run", "--", PY, "-v", "-c", "pass", base=base)
    assert done.returncode == 0
    copy = list_runs(base)[-1] / "whykilled-hook"
    assert f"# {copy}/__pycache__/sitecustomize.{tag}.pyc matches {copy}" in done.stderr
