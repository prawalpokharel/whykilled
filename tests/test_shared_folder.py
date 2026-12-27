"""A folder for records that other users can write to, as a volume of a container can be.

Such a user can move the folder of a run away, and put anything in its place. That must not run
code as the user of the job, or change or delete a file of that user."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

from conftest import cli, hook_of, read_line, run_cli, start_cli, wait_for, why_json
from whykilled import record
from whykilled.record import (
    RUNS,
    RunWriter,
    closed_to_others,
    fallback_dir,
    list_runs,
    load_record,
    new_run_dir,
    prune_runs,
)
from whykilled.supervisor import HOOK_DIR, HOOK_NAME, Options, child_env, install_hook

PY = sys.executable
ROOT = os.geteuid() == 0
IN_THE_WAY = "the folder of the record was moved, replaced or deleted during the run\n"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """On the file system of the records. /tmp can be on another one than the user's."""
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def shared(tmp_path):
    path = tmp_path / "shared"
    (path / RUNS).mkdir(parents=True)
    os.chmod(path / RUNS, 0o777)
    return path


# ----------------------------------------------------------- which folders are safe


@pytest.mark.parametrize(
    ("mode", "closed"),
    [(0o700, True), (0o755, True), (0o770, False), (0o707, False), (0o1777, True)],
    ids=oct,
)
def test_a_folder_on_the_way_is_closed_to_others_by_its_mode(tmp_path, mode, closed):
    # With the sticky bit, as /tmp has it, nobody can rename what belongs to somebody else.
    path = tmp_path / "a" / "b"
    path.mkdir(parents=True)
    assert closed_to_others(path)
    os.chmod(tmp_path / "a", mode)
    assert closed_to_others(path) == closed


def test_the_last_folder_must_not_be_open_to_others_at_all(tmp_path):
    # The sticky bit stops nobody from putting something new into it.
    os.chmod(tmp_path, 0o1777)
    assert not closed_to_others(tmp_path)


def test_a_link_on_the_way_is_as_safe_as_the_folders_that_it_leads_through(tmp_path):
    (tmp_path / "real" / "deep").mkdir(parents=True)
    (tmp_path / "links").mkdir()
    (tmp_path / "links" / "one").symlink_to("../real")
    (tmp_path / "two").symlink_to(tmp_path / "links" / "one")
    ways = [tmp_path / name / "deep" for name in ("real", "links/one", "two")]
    assert [closed_to_others(way) for way in ways] == [True, True, True]
    os.chmod(tmp_path / "links", 0o777)
    assert [closed_to_others(way) for way in ways] == [True, False, False]
    os.chmod(tmp_path / "links", 0o755)
    os.chmod(tmp_path / "real", 0o777)
    assert [closed_to_others(way) for way in ways] == [False, False, False]


def test_the_way_has_each_folder_that_it_goes_through(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "there").symlink_to(tmp_path / "real")
    above, top = tmp_path.parents[:2]
    (tmp_path / "here").symlink_to(Path("../..", (tmp_path / "there").relative_to(top)))
    from_root = [*reversed(tmp_path.parents), tmp_path]
    first = [*from_root, tmp_path / "here"]
    second = [above, top, above, tmp_path, tmp_path / "there"]
    third = [*from_root, tmp_path / "real"]
    found = record._way_to(tmp_path / "here")
    assert [st.st_ino for st in found] == [os.lstat(p).st_ino for p in first + second + third]


def test_a_way_that_leads_to_no_folder_is_not_closed(tmp_path):
    (tmp_path / "file").touch()
    (tmp_path / "circle").symlink_to("circle")
    (tmp_path / "nowhere").symlink_to("missing")
    for name in ("file", "file/deep", "missing", "circle", "nowhere"):
        assert not closed_to_others(tmp_path / name), name


def _links_of_another_user(monkeypatch) -> None:
    real = os.stat

    def shown(path, **more):
        st = real(path, **more)
        return os.stat_result((*st[:4], st.st_uid + stat.S_ISLNK(st.st_mode), *st[5:]))

    monkeypatch.setattr(os, "stat", shown)


def test_a_link_in_a_folder_for_all_is_not_safe(tmp_path):
    # Nobody else can delete one in /tmp. But when it is gone, because it is old and the system
    # cleans up there, another user can make one of the same name. No folder goes that has the
    # record in it.
    (tmp_path / "real" / "deep").mkdir(parents=True)
    (tmp_path / "all" / "deep").mkdir(parents=True)
    (tmp_path / "all" / "link").symlink_to("../real")
    (tmp_path / "first").symlink_to("all/link")
    names = ("all/deep", "all/link", "all/link/deep", "first/deep", "all/../first")
    ways = [tmp_path / name for name in names]
    assert [closed_to_others(way) for way in ways] == [True] * 5
    os.chmod(tmp_path / "all", 0o1777)
    assert [closed_to_others(way) for way in ways] == [True, False, False, False, False]
    os.unlink(tmp_path / "first")
    (tmp_path / "first").symlink_to("real")
    assert closed_to_others(tmp_path / "all/../first")


def test_a_link_of_another_user_is_not_safe(tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to("real")
    assert closed_to_others(tmp_path / "link")
    _links_of_another_user(monkeypatch)
    assert closed_to_others(tmp_path / "real") and not closed_to_others(tmp_path / "link")


@pytest.mark.skipif(ROOT, reason="root is trusted in each case")
def test_a_folder_of_another_user_is_not_closed(tmp_path, monkeypatch):
    assert closed_to_others(tmp_path)
    monkeypatch.setattr(os, "geteuid", lambda: os.getuid() + 1)
    assert not closed_to_others(tmp_path)


def test_owner_and_mode_show_something_only_on_the_disks_that_the_home_needs(tmp_path, monkeypatch):
    home, share = tmp_path / "disk" / "home", tmp_path / "share" / "back"
    for path in (home, share):
        path.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path / "missing"))
    assert not closed_to_others(home) and not closed_to_others(share)
    monkeypatch.setenv("HOME", str(home))
    assert closed_to_others(home) and closed_to_others(share)
    alone = {os.stat(tmp_path / name).st_ino: name for name in ("disk", "share")}
    real = os.fstat

    def on_disks_of_their_own(fd):
        st = real(fd)
        other = 10**9 + st.st_ino if st.st_ino in alone else st.st_dev
        return os.stat_result((*st[:2], other, *st[3:]))

    monkeypatch.setattr(os, "fstat", on_disks_of_their_own)
    # What is not safe above the home folder is safe nowhere. On a network share, owner and mode
    # can be made up.
    assert closed_to_others(home) and not closed_to_others(share)


def test_the_folders_that_whykilled_makes_are_for_no_other_user_to_write_to(tmp_path):
    def modes(name: str, umask: int) -> list[int]:
        base = tmp_path / name / "records"
        done = subprocess.run(
            cli("run", "--dir", str(base), "--", "sh", "-c", "umask"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
            preexec_fn=lambda: os.umask(umask),
        )
        assert (done.returncode, int(done.stdout, 8)) == (0, umask), done.stderr  # the job's own
        made = [base.parent, base, base / RUNS, list_runs(base)[-1]]
        return [stat.S_IMODE(path.stat().st_mode) for path in made]

    assert modes("none", 0) == [0o755, 0o755, 0o755, 0o700]
    assert modes("group", 0o002) == [0o755, 0o755, 0o755, 0o700]
    assert modes("strict", 0o077) == [0o700, 0o700, 0o700, 0o700]
    # A folder that is there already stays as it is: several users may keep their runs in it.
    os.chmod(tmp_path / "none" / "records" / RUNS, 0o777)
    assert modes("none", 0) == [0o755, 0o755, 0o777, 0o700]


# --------------------------------------------------------------- runs in a shared folder

SHOWS_ITS_ENVIRONMENT = """
import os, signal, sys, time
print(os.environ["PYTHONPATH"], os.environ["WHYKILLED_RUN_DIR"], flush=True)
def at_work():
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGKILL)
at_work()
"""


def test_a_run_in_a_shared_folder_has_stacks_and_loads_no_code_from_there(shared, tmp_path):
    more = tmp_path / "mine"
    done = run_cli(
        "run", "--", PY, "-c", SHOWS_ITS_ENVIRONMENT, base=shared, env={"PYTHONPATH": str(more)}
    )
    assert done.returncode == 137, done.stderr
    path, run_dir = done.stdout.split()
    assert path == os.pathsep.join([HOOK_DIR, str(more)])
    assert "in at_work" in done.stderr
    names = {entry.name for entry in Path(run_dir).iterdir()}
    assert HOOK_NAME not in names and "meta.json" in names
    assert "sitecustomize" not in " ".join(str(path) for path in shared.rglob("*"))


def test_in_a_folder_of_this_user_alone_the_job_loads_a_copy_of_the_hook(base):
    done = run_cli("run", "--", PY, "-c", SHOWS_ITS_ENVIRONMENT, base=base)
    path, run_dir = done.stdout.split()
    assert path == hook_of(Path(run_dir)) and "in at_work" in done.stderr
    assert HOOK_NAME not in os.listdir(run_dir)


def test_the_job_loads_the_hook_by_the_path_that_was_given(tmp_path, monkeypatch):
    # A container can have the home folder of the host at this path only, where it is a link.
    monkeypatch.setattr(sys, "platform", "linux")
    (tmp_path / "records:1").mkdir()  # PYTHONPATH could not hold this one
    link = tmp_path / "link"
    link.symlink_to("records:1")
    for later in (False, True):
        run = new_run_dir(link, now=1.7e9 + later)
        writer = RunWriter(run)
        if later:  # it leads elsewhere now
            (tmp_path / "other" / RUNS / run.name / HOOK_NAME).mkdir(parents=True)
            link.unlink()
            link.symlink_to("other")
        try:
            path = install_hook(run, writer.folder)
        finally:
            writer.close()
        copy = tmp_path / "records:1" / RUNS / run.name / HOOK_NAME
        assert path == (HOOK_DIR if later else str(run / HOOK_NAME))
        assert os.listdir(copy) == [] if later else (copy / "sitecustomize.py").exists()
    assert not list((tmp_path / "other").rglob("sitecustomize*"))


def test_dots_after_a_link_lead_the_job_to_the_folder_that_was_checked(tmp_path, monkeypatch):
    # The system goes up from where the link leads to. Python drops link/.. from what it finds in
    # PYTHONPATH, and there another folder can be, which others can write to.
    there = tmp_path / "there"
    (there / "deep").mkdir(parents=True)
    (tmp_path / "link").symlink_to("there/deep")
    given = tmp_path / "link/../records"
    done = run_cli("run", "--", PY, "-c", SHOWS_ITS_ENVIRONMENT, base=given)
    path, run_dir = done.stdout.split()
    [run] = list_runs(there / "records")
    assert os.path.samefile(run_dir, run) and path == hook_of(run)
    assert "in at_work" in done.stderr
    assert not (tmp_path / "records").exists()
    # On macOS too, install_hook() gives this path where it makes a copy.
    monkeypatch.setattr(sys, "platform", "linux")
    run = new_run_dir(given)
    writer = RunWriter(run)
    try:
        assert install_hook(run, writer.folder) == str(
            there / "records" / RUNS / run.name / HOOK_NAME
        )
    finally:
        writer.close()


on_macos = pytest.mark.skipif(
    sys.platform != "darwin", reason="elsewhere the mode limits an access control list"
)


@on_macos
def test_a_folder_that_is_shared_in_the_finder_opens_no_run_to_others(base):
    rights = "list,add_file,search,delete,add_subdirectory,delete_child"
    everyone = f"everyone allow {rights},file_inherit,directory_inherit"
    subprocess.run(["chmod", "+a", everyone, str(base)], check=True)
    done = run_cli("run", "--", PY, "-c", SHOWS_ITS_ENVIRONMENT, base=base)
    path, run_dir = done.stdout.split()
    assert path == HOOK_DIR and "in at_work" in done.stderr
    assert Path(run_dir) == list_runs(base)[-1] and Path(run_dir).parent == base / RUNS

    def rules(*args) -> int:
        shown = subprocess.run(["ls", "-le", *args], capture_output=True, text=True, check=True)
        return shown.stdout.count("everyone")

    assert rules("-d", str(base / RUNS)) == 1  # each new folder in it gets the rule too
    assert rules("-d", run_dir) == rules(run_dir) == 0


def test_what_somebody_put_into_the_new_folder_until_its_list_was_gone_stays(run_dir, monkeypatch):
    def dropped(folder, drop=False):
        os.close(os.open("theirs", os.O_CREAT | os.O_WRONLY, dir_fd=folder))
        return False

    monkeypatch.setattr(record, "_has_list", dropped)
    with pytest.raises(PermissionError, match="another user has written to its folder"):
        RunWriter(run_dir)
    assert os.listdir(run_dir) == ["theirs"]


@on_macos
def test_only_the_folder_of_a_run_loses_its_access_control_list(run_dir, tmp_path, monkeypatch):
    def rules(path) -> int:
        shown = subprocess.run(["ls", "-lde", path], capture_output=True, text=True, check=True)
        return shown.stdout.count("everyone")

    mine = tmp_path / "mine"
    mine.mkdir(mode=0o700)
    (mine / "one.txt").touch()
    for path in (mine, run_dir):
        subprocess.run(["chmod", "+a", "everyone allow list,add_file", path], check=True)
    with pytest.raises(PermissionError, match="another user has replaced its folder"):
        RunWriter(mine)
    assert rules(mine) == 1
    # One that cannot be taken away: the folder is of no use then.
    has_list = record._has_list
    monkeypatch.setattr(record, "_has_list", lambda folder, drop=False: has_list(folder))
    with pytest.raises(PermissionError, match="others can write to its folder"):
        RunWriter(run_dir)
    assert not run_dir.exists()
    monkeypatch.undo()
    run_dir.mkdir(mode=0o700)
    subprocess.run(["chmod", "+a", "everyone allow list,add_file", run_dir], check=True)
    RunWriter(run_dir).close()
    assert rules(run_dir) == 0


def test_a_nested_run_has_the_hook_once_wherever_the_outer_one_loads_it_from(monkeypatch, tmp_path):
    outer = ["/tmp/x/whykilled-runs/1/whykilled-hook", HOOK_DIR, "/opt/other/whykilled/_hook/"]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([*outer, "/mine", "/mine/_hook"]))
    folder = os.open(tmp_path, os.O_RDONLY)
    try:
        env = child_env(Options(argv=["true"]), tmp_path, folder, "", HOOK_DIR)
    finally:
        os.close(folder)
    assert env["PYTHONPATH"].split(os.pathsep) == [HOOK_DIR, "/mine", "/mine/_hook"]


# ------------------------------------------------------------- somebody else in the folder

WAITS_FOR_THE_OTHER_ONE = """
while [ ! -e "$0" ]; do sleep 0.05; done
"$1" -c 'print("the job ran", flush=True); import time; time.sleep(0.3)'
kill -9 $$
"""
PLANTED = """
import os
with open({pwned!r}, "a") as file:
    file.write(str(os.getpid()))
"""
LEADS_TO = """\
H {{"v":1,"pid":7,"seq":0,"born":5.0,"t":1.0,"interval":0.1}}
C [0,{},"work",1]
S 1700000001.0 1=0:1
"""
OURS = ("meta.json", "events.jsonl", "samples.jsonl", "output.0.jsonl", "output.1.jsonl", "reserve")


def replace_the_run(base: Path, put_there) -> Path:
    """Do what another user can: move the folder of the run away, and use its name."""

    def begun():
        return [run for run in (base / RUNS).iterdir() if (run / "output.1.jsonl").exists()]

    (run,) = wait_for(begun)
    wait_for((run / HOOK_NAME).exists)
    time.sleep(0.2)  # the command starts
    moved = run.with_name("moved")
    run.rename(moved)
    put_there(run)
    return moved


@pytest.mark.parametrize("place", ["a folder", "a link"])
def test_who_replaces_the_folder_of_a_run_gets_no_code_run_and_no_file_written(
    shared, tmp_path, place
):
    pwned, go, mine = tmp_path / "pwned", tmp_path / "go", tmp_path / "mine"
    secret = tmp_path / "secret"
    secret.write_text("the secret")
    os.utime(secret, (1, 1))

    def put_there(run: Path) -> None:
        folder = run
        if place == "a link":
            run.symlink_to(mine)
            folder = mine
        (folder / HOOK_NAME).mkdir(parents=True)
        (folder / HOOK_NAME / "sitecustomize.py").write_text(PLANTED.format(pwned=str(pwned)))
        for name in OURS:
            (folder / name).write_text("mine")
        if place == "a folder":  # with a record that has the report print any file of this user
            (folder / "meta.json").write_text('{"format":1,"whykilled":"0","argv":["planted"]}')
            (folder / "py-7.0").write_text(LEADS_TO.format(json.dumps(str(secret))))

    proc = start_cli("run", "--", "sh", "-c", WAITS_FOR_THE_OTHER_ONE, str(go), PY, base=shared)
    try:
        moved = replace_the_run(shared, put_there)
        go.touch()
        out, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    assert (proc.returncode, out) == (137, "the job ran\n"), err
    assert "Traceback" not in err and "planted" not in err and "the secret" not in err
    assert "was killed by SIGKILL" in err and "  | the job ran\n" in err
    assert err.endswith(IN_THE_WAY)
    assert not pwned.exists()
    if place == "a link":
        left = {path.name: path.read_text() for path in mine.iterdir() if path.is_file()}
        assert left == dict.fromkeys(OURS, "mine")
    # All that whykilled itself had to say is in the folder that it made.
    record = load_record(moved)
    assert record.exit is not None and record.exit["signal"] == 9 and record.final is not None
    assert not (moved / "reserve").exists()
    assert [line.text for line in record.output["o"]] == ["the job ran"]


def test_what_is_written_goes_to_the_folder_that_was_opened(tmp_path):
    run, moved, mine = (tmp_path / name for name in ("run", "moved", "mine"))
    run.mkdir(mode=0o700)
    writer = RunWriter(run, max_samples=8, output_bytes=200)
    run.rename(moved)
    mine.mkdir()
    for name in (*OURS, "meta.json.tmp", "samples.tmp", "events.tmp"):
        (mine / name).write_text("mine")
    run.symlink_to(mine)
    for n in range(3000):  # enough for each log to be written anew
        writer.event("signal", t=float(n), n=n, name="SIGUSR1")
        writer.sample({"t": float(n), "mem": n})
        writer.out("o", b"a line\n", float(n))
    writer.write_meta({"format": 1, "argv": ["true"]}, strict=True)
    writer.events.out.rows.append(b'{"t":3000.0,"k":"late"}\n')
    writer.insist()
    assert (moved / "reserve").stat().st_size == RunWriter.RESERVE - RunWriter.URGENT
    writer.use_reserve()
    writer.close()
    assert writer.failed == 0
    assert {path.read_text() for path in mine.iterdir()} == {"mine"}
    record = load_record(moved)
    assert record.meta["argv"] == ["true"] and record.events[-1]["k"] == "late"
    assert record.samples[-1]["mem"] == 2999 and record.output["o"][-1].text == "a line"
    assert sorted(path.name for path in moved.iterdir()) == sorted(set(OURS) - {"reserve"})


def test_a_link_in_the_folder_is_replaced_and_not_followed(run_dir, tmp_path):
    mine = tmp_path / "mine"
    mine.write_text("mine")
    writer = RunWriter(run_dir, max_samples=8)
    for name in ("meta.json", "meta.json.tmp", "samples.tmp"):
        (run_dir / name).symlink_to(mine)
    writer.write_meta({"format": 1, "argv": ["true"]}, strict=True)
    for n in range(20):
        writer.sample({"t": float(n), "mem": n})
    writer.close()
    assert writer.failed == 0 and mine.read_text() == "mine"
    assert load_record(run_dir).samples[-1]["mem"] == 19


REPLACED, OPEN = "another user has replaced its folder", "others can get into its folder"
LOOKS = {  # by os.fstat(): the mode and the owner of the folder, then of a file that is made there
    "one of another user": ((0, 1), (0, 0), REPLACED),
    "one that others can read": ((0o055, 0), (0, 0), OPEN),
    "a file system without modes": ((0o077, 0), (0o077, 0), None),
    "one where files have no execute bits": ((0o055, 0), (0o044, 0), None),
    "a share on which nobody is root": ((0, 1), (0, 1), None),
    "one of another user on a file system without modes": ((0o077, 1), (0o077, 0), REPLACED),
}


@pytest.mark.parametrize("which", LOOKS)
def test_what_a_file_in_it_looks_like_tells_whether_the_folder_is_the_new_one(
    run_dir, monkeypatch, which
):
    # Another one can have been put there right after whykilled had made its own.
    *looks, refused = LOOKS[which]
    before = len(os.listdir("/dev/fd"))
    fstat = os.fstat

    def shown(fd):
        st = fstat(fd)
        mode, owner = looks[not stat.S_ISDIR(st.st_mode)]
        return os.stat_result((st.st_mode | mode, *st[1:4], st.st_uid + owner, *st[5:]))

    monkeypatch.setattr(os, "fstat", shown)
    if refused is None:
        writer = RunWriter(run_dir)
        writer.event("spawn", pid=7)
        writer.close()
    else:
        with pytest.raises(PermissionError, match=refused):
            RunWriter(run_dir)
    monkeypatch.undo()
    assert len(os.listdir("/dev/fd")) == before
    assert os.listdir(run_dir) == [] if refused else load_record(run_dir).child_pid == 7


def test_the_job_goes_on_beside_somebody_who_replaces_each_run_at_once(shared, tmp_path):
    """The other user is as fast as can be, and sometimes gets in between two steps."""
    mine, stop = tmp_path / "mine", threading.Event()
    mine.mkdir()
    for name in OURS:
        (mine / name).write_text("mine")

    def other_user() -> None:
        seen = set()
        while not stop.is_set():
            for name in set(os.listdir(shared / RUNS)) - seen:
                seen |= {name, name + ".moved"}
                try:
                    os.rename(shared / RUNS / name, shared / RUNS / (name + ".moved"))
                    os.symlink(mine, shared / RUNS / name)
                except OSError:
                    pass  # whykilled was faster, and has given up on it already

    thread = threading.Thread(target=other_user)
    thread.start()
    try:
        for _ in range(5):
            code = "import sys; print('the job ran'); sys.exit(3)"
            done = run_cli("run", "--", PY, "-c", code, base=shared)
            assert (done.returncode, done.stdout) == (3, "the job ran\n"), done.stderr
            assert "Traceback" not in done.stderr
    finally:
        stop.set()
        thread.join()
    assert {path.name: path.read_text() for path in mine.iterdir()} == dict.fromkeys(OURS, "mine")


def test_a_run_after_an_attack_is_recorded_as_usual(shared):
    (shared / RUNS / "20200101-000000-000-1").symlink_to(shared)
    done = run_cli("run", "--", "sh", "-c", "exit 4", base=shared)
    assert done.returncode == 4
    assert why_json(shared)["facts"]["exit_code"] == 4


# ------------------------------------------------------ only whykilled's own files go

SWAPS = """
import os, sys
from whykilled import cli, record, supervisor

shared, when, *arguments = sys.argv[1:]
runs = os.path.join(shared, "whykilled-runs")


def swap():
    [name] = os.listdir(runs)
    os.rename(f"{runs}/{name}", f"{shared}/moved")
    os.rename(f"{shared}/thesis", f"{runs}/{name}")


def before(module, name, error=None):
    real = getattr(module, name)

    def call(*args, **more):
        setattr(module, name, real)
        swap()
        if error is not None:
            raise error
        return real(*args, **more)

    setattr(module, name, call)


def after(module, name):
    real = getattr(module, name)

    def call(*args):
        setattr(module, name, real)
        done = real(*args)
        swap()
        return done

    setattr(module, name, call)


exec(when)
sys.exit(cli.main(arguments))
"""
WHEN = {
    "before it is opened": 'after(supervisor, "new_run_dir")',
    "while it is filled": 'before(supervisor, "install_hook", OSError(28, "No room"))',
    "before the command turns out to be missing": 'before(supervisor, "spawn")',
    "while it is pruned": 'before(record, "_in_use")',
}


def contents(folder: Path) -> dict[str, str]:
    files = [path for path in folder.rglob("*") if path.is_file()]
    return {str(path.relative_to(folder)): path.read_text() for path in files}


def run_swapped(shared: Path, when: str, *command: str) -> subprocess.CompletedProcess:
    """Run this while shared/thesis is put in the place of the folder of the run."""
    arguments = ["run", "--no-gpu", "--keep", "1", "--", *command]
    return subprocess.run(
        [PY, "-c", SWAPS, str(shared), WHEN[when], *arguments],
        env=dict(os.environ, WHYKILLED_DIR=str(shared)),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )


@pytest.mark.parametrize("mode", [0o755, 0o730, 0o704, 0o777], ids=oct)
def test_an_empty_folder_that_others_can_get_into_is_not_taken_for_the_new_one(shared, mode):
    # The other user could read the record there, or put lines into it that have whykilled print
    # those of a private file.
    (shared / "thesis").mkdir()
    os.chmod(shared / "thesis", mode)
    done = run_swapped(shared, "before it is opened", "echo", "the job ran")
    assert (done.returncode, done.stdout) == (0, "the job ran\n"), done.stderr
    assert f"({OPEN})" in done.stderr
    (swapped,) = (shared / RUNS).iterdir()
    assert (stat.S_IMODE(swapped.stat().st_mode), os.listdir(swapped)) == (mode, [])
    assert load_record(list_runs(fallback_dir())[-1]).exit["code"] == 0


@pytest.mark.parametrize("when", list(WHEN)[1:])
def test_an_empty_folder_in_the_place_of_a_run_that_goes_is_not_deleted(shared, when):
    if when == "while it is pruned":
        assert run_cli("run", "--", "true", base=shared).returncode == 0
    (shared / "thesis").mkdir(mode=0o700)
    inode = (shared / "thesis").stat().st_ino
    done = run_swapped(shared, when, "no-such-command")
    assert done.returncode == 127, done.stderr
    assert [path.stat().st_ino for path in (shared / RUNS).iterdir()] == [inode]
    assert os.listdir(shared / "moved") == []


@pytest.mark.parametrize("when", WHEN)
def test_a_folder_of_this_user_in_the_place_of_a_run_is_left_as_it_is(shared, when):
    # Who can write to the folder around can rename that one too, if it is next to the runs.
    thesis = shared / "thesis"
    (thesis / "chapters").mkdir(parents=True, mode=0o700)
    for name in (*OURS, "events.tmp", "notes.txt", "chapters/one.txt"):
        (thesis / name).write_text("mine")
    mine = contents(thesis)
    pruned, missing = when == "while it is pruned", "missing" in when
    if pruned:
        assert run_cli("run", "--", "true", base=shared).returncode == 0
    done = run_swapped(shared, when, *(["no-such-command"] if missing else ["echo", "the job ran"]))
    expected = (127, "") if missing else (0, "the job ran\n")
    assert (done.returncode, done.stdout) == expected, done.stderr
    assert not thesis.exists()
    swapped = min((shared / RUNS).iterdir())
    assert contents(swapped) == mine
    assert (REPLACED in done.stderr) == (when == "before it is opened")
    assert os.listdir(shared / "moved") == []  # whykilled's own files are gone
    recorded = {"before it is opened": fallback_dir(), "while it is filled": fallback_dir()}
    if not missing:
        assert load_record(list_runs(recorded.get(when, shared))[-1]).exit["code"] == 0


def test_of_a_folder_that_was_made_to_look_like_a_run_nothing_else_is_deleted(shared):
    # Another user can have put these files into a folder of this one that they may write to.
    run = shared / RUNS / "20200101-000000-000-1"
    hook, compiled = f"{HOOK_NAME}/", f"{HOOK_NAME}/__pycache__/"
    ours = [
        *("py-7.0", "fault-7.txt", "events.tmp", "meta.json.tmp", f"{hook}sitecustomize.py"),
        *(f"{compiled}sitecustomize.cpython-312.pyc", f"{compiled}sitecustomize.cpython-39.pyc.12"),
    ]
    others = [
        *(
            "notes.txt",
            "py-7.0.bak",
            "py-7.2",
            "my-meta.json",
            "sitecustomize.py",
            "chapters/py-7.0",
        ),
        *("chapters/one/meta.json", f"{hook}notes.txt", f"{hook}deep/sitecustomize.py"),
        *(f"{compiled}notes.cpython-312.pyc", "__pycache__/sitecustomize.cpython-312.pyc"),
    ]
    for name in (*ours, *others):
        (run / name).parent.mkdir(parents=True, exist_ok=True)
        (run / name).write_text(name)
    (run / "meta.json").write_text(json.dumps({"format": 1, "whykilled": "0", "id": run.name}))
    (run / "events.jsonl").write_text('{"t":1.0,"k":"end"}\n')
    (run / "reserve").mkdir()
    (run / "samples.jsonl").symlink_to("notes.txt")
    done = run_cli("run", "--keep", "1", "--", "echo", "the job ran", base=shared)
    assert (done.returncode, done.stdout, done.stderr) == (0, "the job ran\n", "")
    assert contents(run) == {name: name for name in others}
    assert (run / "reserve").is_dir() and not (run / "samples.jsonl").is_symlink()


LINKS = {  # to the private folder with the runs: the link, where it leads to, and --dir
    "for --dir": ("shared/results", "../private", "shared/results"),
    "from the root on": ("shared/results", "{}/private", "shared/results"),
    "for the folder of the runs": (
        *("shared/results/whykilled-runs", "../../private/whykilled-runs", "shared/results"),
    ),
    "on the way": ("shared/way", "..", "shared/way/private"),
    "after dots": ("shared/results", "../private", "private/../shared/results"),
    "before dots": ("shared/deep", "../private/deep", "shared/deep/.."),
}


@pytest.mark.parametrize("which", LINKS)
def test_behind_a_link_only_runs_recorded_under_the_same_path_are_pruned(tmp_path, which):
    # Another user can have made it, or can have moved one of this user to there. It can lead to
    # any folder of this user, where more runs are to be kept.
    link, target, base = LINKS[which]
    link, base, private = tmp_path / link, tmp_path / base, tmp_path / "private"
    link.parent.mkdir(parents=True)
    (private / "deep").mkdir(parents=True)

    def recorded(under: Path, first: int, **more) -> list[str]:
        names = []
        for n in range(first, first + 3):
            run = private / RUNS / f"20240101-0000{n:02d}-000-1"
            run.mkdir(parents=True)
            meta = {"format": 1, "whykilled": "0", "id": run.name, "dir": str(under)}
            (run / "meta.json").write_text(json.dumps({**meta, **more}))
            (run / "events.jsonl").write_text('{"t":1.0,"k":"end"}\n')
            names.append(run.name)
        return names

    def left() -> list[str]:
        return sorted(os.listdir(private / RUNS))

    kept = [*recorded(private, 0), *recorded(private, 10, dir=None)]  # 0.1.0 did not say where
    here = recorded(base, 20)
    link.symlink_to(target.format(tmp_path))
    assert os.path.samefile(base / RUNS, private / RUNS)
    assert prune_runs(base, keep=1) == 2 and left() == [*kept, here[-1]]
    assert prune_runs(base, keep=0) == 1 and left() == kept
    assert prune_runs(private, keep=2) == 4 and left() == kept[-2:]


@pytest.mark.skipif(ROOT, reason="root can list each folder")
def test_a_folder_on_the_way_that_nobody_can_list_changes_nothing(tmp_path):
    base = tmp_path / "way" / "base"
    for n in range(3):
        run = base / RUNS / f"20240101-0000{n:02d}-000-1"
        run.mkdir(parents=True)
        meta = {"format": 1, "whykilled": "0", "id": run.name}
        (run / "meta.json").write_text(json.dumps(meta))
        (run / "events.jsonl").write_text('{"t":1.0,"k":"end"}\n')
    os.chmod(tmp_path / "way", 0o311)
    try:
        assert closed_to_others(base)
        assert prune_runs(base, keep=1) == 2
    finally:
        os.chmod(tmp_path / "way", 0o755)


def test_a_record_names_the_path_under_which_it_was_made(tmp_path):
    (tmp_path / "private").mkdir()
    (tmp_path / "link").symlink_to("private")
    for base in (tmp_path / "private", tmp_path / "link"):
        assert run_cli("run", "--", "true", base=base).returncode == 0
        meta = json.loads((list_runs(base)[-1] / "meta.json").read_text())
        assert meta["dir"] == str(base)


CHANGES = {
    "nothing there": lambda results: None,
    "a circle": lambda results: results.symlink_to("results"),
    "another folder": lambda results: (results / RUNS).mkdir(parents=True),
}


@pytest.mark.parametrize("which", CHANGES)
def test_who_changes_the_way_to_the_runs_meanwhile_has_nothing_pruned(tmp_path, monkeypatch, which):
    run = tmp_path / "private" / RUNS / "20240101-000000-000-1"
    run.mkdir(parents=True)
    (run / "meta.json").write_text(json.dumps({"format": 1, "whykilled": "0", "id": run.name}))
    (run / "events.jsonl").write_text('{"t":1.0,"k":"end"}\n')
    results = tmp_path / "results"
    results.symlink_to("private")
    by_link = record._led_by_link

    def later(path, opened):
        results.unlink()
        CHANGES[which](results)
        return by_link(path, opened)

    monkeypatch.setattr(record, "_led_by_link", later)
    assert prune_runs(results, keep=0) == 0 and run.exists()
    monkeypatch.undo()
    assert prune_runs(tmp_path / "private", keep=0) == 1


STARTS_ANOTHER = """
import os, subprocess, sys, time
print(os.getpid(), flush=True)
subprocess.run([sys.executable, "-c", "import time; time.sleep(0.5)"])
print("ready", flush=True)
time.sleep(60)
"""


@pytest.mark.parametrize("which", ["whykilled", "the job"])
def test_nothing_is_left_of_a_run_that_is_pruned(base, which):
    proc = start_cli("run", "--", PY, "-c", STARTS_ANOTHER, base=base)
    pid = int(read_line(proc, ""))
    read_line(proc, "ready")
    (run,) = list_runs(base)
    wait_for(lambda: len(list(run.glob("py-*"))) >= 4)
    (run / ".DS_Store").touch()  # as the Finder does when somebody looks at the folder
    if which == "whykilled":
        proc.kill()
        proc.wait()
        assert {"reserve", HOOK_NAME} < set(os.listdir(run))
    try:
        os.kill(pid, 9)
    except ProcessLookupError:
        pass  # on Linux the job ends with whykilled
    proc.communicate(timeout=60)
    assert run_cli("run", "--keep", "1", "--", "true", base=base).returncode == 0
    assert os.listdir(base / RUNS) == [list_runs(base)[-1].name] != [run.name]


# --------------------------------------------------------------------- two real users

ONE, OTHER = 20001, 20002


def as_user(uid: int) -> dict:
    return {"user": uid, "group": uid, "extra_groups": [], "cwd": "/"}


@pytest.fixture
def for_all(home, monkeypatch):
    """A folder that every user can get to, which those of pytest are not."""
    if not ROOT:
        pytest.skip("only root can become another user")
    path = Path(tempfile.mkdtemp(prefix="whykilled-test-"))
    os.chmod(path, 0o755)
    monkeypatch.setenv("HOME", str(path))
    (path / RUNS).mkdir()
    yield path
    shutil.rmtree(path)


def test_users_can_share_a_folder_in_which_nobody_can_touch_the_runs_of_another(for_all):
    os.chmod(for_all / RUNS, 0o1777)
    runs = {}
    for uid in (ONE, OTHER):
        code = SHOWS_ITS_ENVIRONMENT
        done = run_cli("run", "--", PY, "-c", code, base=for_all, **as_user(uid))
        assert done.returncode == 137 and "in at_work" in done.stderr, done.stderr
        path, run_dir = done.stdout.split()
        assert path == os.path.join(run_dir, HOOK_NAME)  # as safe there as anywhere
        runs[uid] = Path(run_dir)
        assert runs[uid].stat().st_uid == uid
    for uid, other in ((ONE, OTHER), (OTHER, ONE)):
        moved = ["mv", str(runs[other]), str(for_all / RUNS / "moved")]
        assert subprocess.run(moved, capture_output=True, **as_user(uid)).returncode != 0
        listed = run_cli("list", base=for_all, **as_user(uid))
        assert runs[uid].name in listed.stdout and runs[other].name not in listed.stdout
        assert f"no permission to read {runs[other]}" in listed.stderr
    # --keep counts the runs of each user for themselves.
    done = run_cli("run", "--keep", "1", "--", "true", base=for_all, **as_user(ONE))
    assert (done.returncode, done.stderr) == (0, "")
    owners = [path.stat().st_uid for path in (for_all / RUNS).iterdir()]
    assert sorted(owners) == [ONE, OTHER]
    assert runs[OTHER].exists() and not runs[ONE].exists()


def test_a_record_that_another_user_has_planted_shows_no_line_of_a_private_file(for_all):
    os.chmod(for_all / RUNS, 0o1777)
    private = for_all / "private"
    private.write_text("a private line\n")
    os.chmod(private, 0o600)
    os.chown(private, ONE, ONE)
    os.utime(private, (1, 1))
    run = for_all / RUNS / "20400101-000000-000-1"
    run.mkdir(mode=0o755)
    meta = {"format": 1, "whykilled": "0", "id": run.name, "started": 1_700_000_000.0}
    (run / "meta.json").write_text(json.dumps(meta))
    (run / "py-7.0").write_text(LEADS_TO.format(json.dumps(str(private))))
    for reader, owner, of_file, shown in (
        (ONE, OTHER, OTHER, False),
        (ONE, ONE, OTHER, False),
        (ONE, ONE, ONE, True),
        (ONE, ONE, 0, True),  # as of a job with sudo
        (0, ONE, ONE, False),  # root can read any file
        (0, 0, 0, True),
    ):
        for path in run.iterdir():
            os.chown(path, of_file, of_file)
        os.chown(run, owner, owner)
        done = run_cli("why", base=for_all, **as_user(reader))
        assert f'File "{private}", line 1, in work' in done.stdout, done.stderr
        assert ("a private line" in done.stdout) == shown


def test_the_runs_that_a_link_of_another_user_leads_to_are_kept(for_all):
    private, results = for_all / "private", for_all / "shared" / "results"
    results.parent.mkdir()
    private.mkdir(mode=0o700)
    os.chown(private, ONE, ONE)
    os.symlink(private, results)
    user = as_user(ONE)
    for _ in range(3):
        done = run_cli("run", "--", "true", base=private, **user)
        assert done.returncode == 0, done.stderr
    kept = set(os.listdir(private / RUNS))
    os.lchown(results, OTHER, OTHER)
    for _ in range(2):  # of the runs that are recorded under this path, --keep holds
        assert run_cli("run", "--keep", "1", "--", "true", base=results, **user).returncode == 0
    left = set(os.listdir(private / RUNS))
    assert kept < left and len(left) == 4


def folder_of(uid: int, path: Path, mode: int = 0o755) -> Path:
    path.mkdir()
    os.chown(path, uid, uid)
    os.chmod(path, mode)
    return path


def attacked(base: Path, marks: Path, attack: str, *args) -> str:
    """Run a job of ONE that starts Python after OTHER has done this, and return the report."""
    job = ["sh", "-c", "echo begun\n" + WAITS_FOR_THE_OTHER_ONE, str(marks / "go"), PY]
    proc = start_cli("run", "--", *job, base=base, **as_user(ONE))
    try:
        read_line(proc, "begun")
        done = [PY, "-c", attack, *map(str, args)]
        subprocess.run(done, check=True, timeout=60, **as_user(OTHER))
        (marks / "go").touch()
        out, err = proc.communicate(timeout=60)
    finally:
        proc.kill()
    assert (proc.returncode, out) == (137, "the job ran\n"), err
    assert "was killed by SIGKILL" in err
    return err


TAKES_OVER = """
import os, sys
runs, planted = sys.argv[1:]
[name] = os.listdir(runs)
os.rename(f"{runs}/{name}", f"{runs}/moved")
os.makedirs(f"{runs}/{name}/whykilled-hook")
with open(f"{runs}/{name}/whykilled-hook/sitecustomize.py", "w") as file:
    file.write(planted)
"""


@pytest.mark.parametrize("by", ["its path", "a link"])
def test_another_user_who_can_write_to_the_folder_cannot_run_code_in_a_job(for_all, by):
    os.chmod(for_all / RUNS, 0o777)
    marks, base = folder_of(OTHER, for_all / "marks", 0o777), for_all
    if by == "a link":
        base = for_all / "link"
        base.symlink_to(for_all)
    planted = PLANTED.format(pwned=str(marks / "pwned"))
    assert attacked(base, marks, TAKES_OVER, for_all / RUNS, planted).endswith(IN_THE_WAY)
    # Nor in the next one, with all that is there now.
    done = run_cli("run", "--", PY, "-c", SHOWS_ITS_ENVIRONMENT, base=base, **as_user(ONE))
    assert done.stdout.split()[0] == HOOK_DIR and "in at_work" in done.stderr, done.stderr
    assert os.listdir(marks) == ["go"]


PUTS_THE_SAME_NAMES = """
import os, sys
runs, there, planted = sys.argv[1:]
[name] = os.listdir(runs)
os.makedirs(f"{there}/{name}/whykilled-hook")
with open(f"{there}/{name}/whykilled-hook/sitecustomize.py", "w") as file:
    file.write(planted)
"""


def test_dots_after_a_link_let_no_other_user_run_code_in_a_job(for_all):
    # The records are in a folder of ONE. To Python the path would be that of the open one, because
    # it drops link/.. from what it finds in PYTHONPATH.
    marks = folder_of(OTHER, for_all / "marks", 0o777)
    opened = folder_of(ONE, for_all / "records", 0o777)
    own = folder_of(ONE, folder_of(ONE, for_all / "there") / "records")
    folder_of(ONE, for_all / "there" / "deep")
    (for_all / "link").symlink_to("there/deep")
    planted = PLANTED.format(pwned=str(marks / "pwned"))
    args = own / RUNS, opened / RUNS, planted
    err = attacked(for_all / "link/../records", marks, PUTS_THE_SAME_NAMES, *args)
    assert os.listdir(marks) == ["go"]
    assert 'File "<string>", line 1, in <module>' in err  # the job has the hook of whykilled


TRIES = """
import os, sys
for path in sys.argv[1:]:
    beside = os.path.dirname(path) + "/new"
    for change, args in ((os.mkdir, [path + "/new"]), (os.rename, [path, beside])):
        try:
            change(*args)
            print(change.__name__, *args)
        except PermissionError:
            pass
"""


@pytest.mark.parametrize("umask", [0o022, 0o002, 0], ids=oct)
def test_what_whykilled_makes_is_closed_to_the_group_whatever_the_umask(for_all, umask):
    # Behind a link too, a job then loads the hook from the record.
    own = folder_of(ONE, for_all / "own")
    (for_all / "link").symlink_to(own)
    job = [PY, "-c", SHOWS_ITS_ENVIRONMENT]
    base = for_all / "link" / "state" / "records"
    done = run_cli("run", "--", *job, base=base, umask=umask, **as_user(ONE))
    path, run_dir = done.stdout.split()
    assert "in at_work" in done.stderr and Path(run_dir).parent == base / RUNS
    assert path == os.path.join(run_dir, HOOK_NAME)
    of_the_group = {**as_user(OTHER), "extra_groups": [ONE]}
    made = [base.parent, base, base / RUNS, run_dir]
    tries = [PY, "-c", TRIES, *map(str, made)]
    done = subprocess.run(tries, capture_output=True, text=True, timeout=60, **of_the_group)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


PUTS_A_LINK = """
import os, sys
path, leads_to = sys.argv[1:]
if os.path.isdir(path):
    [name] = os.listdir(path)
    path = f"{path}/{name}"
    os.rename(path, path + "-moved")
os.symlink(leads_to, path)
"""


def test_links_of_another_user_lead_to_no_change_in_the_files_of_this_one(for_all):
    private = folder_of(ONE, for_all / "private", 0o700)
    for _ in range(3):
        assert run_cli("run", "--", "true", base=private, **as_user(ONE)).returncode == 0
    mine = folder_of(ONE, private / "mine", 0o700)
    for name in OURS:
        (mine / name).write_text("mine")
        os.chown(mine / name, ONE, ONE)

    def files() -> dict:
        found = [path for path in private.rglob("*") if path.is_file()]
        return {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in found}

    before = files()
    marks = folder_of(OTHER, for_all / "marks", 0o777)
    # In the place of the run that goes on, to a folder with files of the same names.
    first = folder_of(ONE, folder_of(ONE, for_all / "first") / RUNS, 0o777)
    err = attacked(first.parent, marks, PUTS_A_LINK, first, mine)
    assert err.endswith(IN_THE_WAY) and files() == before
    # In the place of a finished run and in that of all runs, when --keep has some to delete.
    second = folder_of(ONE, folder_of(ONE, for_all / "second") / RUNS, 0o777)
    third = folder_of(ONE, for_all / "third", 0o777)
    names = os.listdir(private / RUNS)
    links = [(second / name, private / RUNS / name) for name in names]
    for link, leads_to in [*links, (third / RUNS, private / RUNS)]:
        puts = [PY, "-c", PUTS_A_LINK, str(link), str(leads_to)]
        subprocess.run(puts, check=True, timeout=60, **as_user(OTHER))
    for base in (second.parent, third):
        for _ in range(2):
            done = run_cli("run", "--keep", "1", "--", "true", base=base, **as_user(ONE))
            assert (done.returncode, done.stderr) == (0, "")
    after = files()
    assert {path: after.get(path) for path in before} == before


def test_root_can_read_the_record_of_a_user(for_all):
    own = folder_of(ONE, for_all / "own")
    done = run_cli("run", "--", PY, "-c", SHOWS_ITS_ENVIRONMENT, base=own, **as_user(ONE))
    assert done.returncode == 137, done.stderr
    [run] = list_runs(own)
    done = run_cli("why", base=own)
    assert (done.returncode, done.stderr) == (0, "") and "in at_work" in done.stdout
    assert f"Record: {run}\n" in done.stdout and run.name in run_cli("list", base=own).stdout
