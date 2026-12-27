"""Readers, against fake /proc and cgroup trees."""

from __future__ import annotations

import errno
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import GIB, LINUX, MIB, v2_files, write_tree
from whykilled import probes
from whykilled.probes import (
    KMSG_KILL,
    Cgroup,
    KernelLog,
    Probe,
    absolute_path,
    cgroup_from_dir,
    exit_readings,
    libc_version,
    locate_cgroup,
    parse_kmsg,
    parse_mountinfo,
    parse_nvidia_line,
    parse_pressure,
    parse_proc_cgroup,
    read_cgroup,
    read_cgroup_static,
    read_clocks,
    read_dying,
    read_host_linux,
    read_tree_linux,
)

OOM_LINE = "Memory cgroup out of memory: Killed process 9 (python) total-vm:1kB"

# mountinfo lines as the kernel prints them (fields shortened only in the device numbers)
V2_HOST_MOUNT = (
    "35 25 0:30 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:9 - cgroup2 cgroup2 "
    "rw,nsdelegate,memory_recursiveprot\n"
)
V2_CONTAINER_MOUNT = (
    "1432 1425 0:29 / /sys/fs/cgroup ro,nosuid,nodev,noexec,relatime - cgroup2 cgroup "
    "rw,nsdelegate,memory_recursiveprot\n"
)
V1_MOUNTS = (
    "40 34 0:35 /docker/abc /sys/fs/cgroup/cpu,cpuacct ro,nosuid master:15 - cgroup cgroup "
    "rw,cpu,cpuacct\n"
    "43 34 0:38 /docker/abc /sys/fs/cgroup/memory ro,nosuid,nodev,noexec,relatime master:18 - "
    "cgroup cgroup rw,memory\n"
)


def v2_files_below(name):
    return {f"{name}/{key}": value for key, value in v2_files().items()}


# ----------------------------------------------------------------------------- parsing


def test_parse_proc_cgroup_v2_only():
    assert parse_proc_cgroup("0::/user.slice/session-3.scope\n") == (
        None,
        "/user.slice/session-3.scope",
    )


def test_parse_proc_cgroup_v1_and_hybrid():
    text = "12:memory:/docker/abc\n5:cpu,cpuacct:/docker/abc\n1:name=systemd:/x\n0::/y\n"
    assert parse_proc_cgroup(text) == ("/docker/abc", "/y")


def test_parse_proc_cgroup_keeps_colons_in_the_path():
    assert parse_proc_cgroup("0::/a:b/c\n") == (None, "/a:b/c")


def test_parse_mountinfo_keeps_only_cgroup_mounts_and_unescapes():
    text = (
        "22 1 0:21 / /proc rw - proc proc rw\n"
        + V2_HOST_MOUNT
        + "50 1 0:40 / /mnt/with\\040space rw - cgroup2 cgroup2 rw\n"
    )
    mounts = parse_mountinfo(text)
    assert [m[0] for m in mounts] == ["cgroup2", "cgroup2"]
    assert mounts[0][1:3] == ("/", "/sys/fs/cgroup")
    assert mounts[1][2] == "/mnt/with space"


def test_parse_pressure():
    text = "some avg10=12.50 avg60=3.00 avg300=1.00 total=99\nfull avg10=4.25 avg60=0 total=1\n"
    assert parse_pressure(text) == {"some": 12.5, "full": 4.25}
    assert parse_pressure(None) == {}
    assert parse_pressure("garbage\n") == {}


def test_parse_kmsg_and_kill_line():
    raw = (
        b"4,1234,5678901,-;Memory cgroup out of memory: Killed process 4242 (python) total-vm:1kB\n"
    )
    t, message = parse_kmsg(raw)
    assert t == 5.678901 and message.startswith("Memory cgroup out of memory")
    match = KMSG_KILL.search(message)
    assert match.group(1, 2, 3) == ("Memory cgroup out of memory", "4242", "python")
    host_line = "Out of memory: Killed process 77 (leak.py) total-vm:9kB, anon-rss:8kB"
    assert KMSG_KILL.search(host_line).group(1, 2, 3) == ("Out of memory", "77", "leak.py")
    assert parse_kmsg(b"no separator here") is None
    assert parse_kmsg(b"4,12;no time") is None and parse_kmsg(b"4,12,a,-;no time") is None


def test_parse_nvidia_line():
    assert parse_nvidia_line("0, 1234, 24564, 87") == [0, 1234, 24564, 87]
    assert parse_nvidia_line("1, 10, 24564, [N/A]") == [1, 10, 24564, None]
    assert parse_nvidia_line("index, memory.used [MiB]") is None
    assert parse_nvidia_line("") is None


# --------------------------------------------------------------------- locating a cgroup


def test_locate_v2_in_a_container(tmp_path):
    # A container with its own cgroup namespace: the path is "/" and the mount is the cgroup.
    write_tree(
        tmp_path,
        {"proc/self/cgroup": "0::/\n", "proc/self/mountinfo": V2_CONTAINER_MOUNT},
    )
    write_tree(tmp_path / "sys/fs/cgroup", v2_files())
    found = locate_cgroup("self", str(tmp_path))
    assert found is not None and found.version == 2
    assert found.dir == str(tmp_path / "sys/fs/cgroup")
    assert found.own is True and found.ancestors == []
    # A limit above it would not show: the top of the mount has a type, unlike the root.
    assert found.whole is False
    write_tree(tmp_path / "sys/fs/cgroup", {"cgroup.controllers": "memory\n"})
    write_tree(tmp_path / "sys/fs/cgroup", {"cgroup.type": "domain\n"})
    assert locate_cgroup("self", str(tmp_path)).whole is False


def test_locate_v2_on_a_host_walks_up_and_lists_parents(tmp_path):
    leaf = "user.slice/user-1000.slice/session-3.scope"
    write_tree(
        tmp_path,
        {"proc/self/cgroup": f"0::/{leaf}\n", "proc/self/mountinfo": V2_HOST_MOUNT},
    )
    root = tmp_path / "sys/fs/cgroup"
    write_tree(root / leaf, v2_files())
    write_tree(root / "user.slice/user-1000.slice", v2_files(limit=1 * GIB))
    write_tree(root / "user.slice", v2_files(limit="max"))
    write_tree(root, {"cgroup.controllers": "memory\n"})  # the root has no memory.events
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(root / leaf) and found.own is True
    assert found.ancestors == [
        str(root / "user.slice/user-1000.slice"),
        str(root / "user.slice"),
    ]
    assert found.whole is True
    static = read_cgroup_static(found)
    assert [p["max"] for p in static["parents"]] == [1 * GIB, None]


def test_locate_v2_falls_back_to_a_parent_without_memory_files_in_the_leaf(tmp_path):
    write_tree(
        tmp_path,
        {"proc/self/cgroup": "0::/a/b\n", "proc/self/mountinfo": V2_HOST_MOUNT},
    )
    root = tmp_path / "sys/fs/cgroup"
    (root / "a/b").mkdir(parents=True)
    write_tree(root / "a", v2_files())
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(root / "a")
    assert found.own is False  # the counters there are shared with sibling cgroups


def test_locate_v2_root_cgroup_has_nothing_to_read(tmp_path):
    write_tree(
        tmp_path,
        {
            "proc/self/cgroup": "0::/\n",
            "proc/self/mountinfo": V2_HOST_MOUNT,
            "sys/fs/cgroup/cgroup.controllers": "memory\n",
        },
    )
    assert locate_cgroup("self", str(tmp_path)) is None


def test_locate_v1_in_a_container(tmp_path):
    write_tree(
        tmp_path,
        {
            "proc/self/cgroup": "12:memory:/docker/abc\n5:cpu,cpuacct:/docker/abc\n",
            "proc/self/mountinfo": V1_MOUNTS,
            "sys/fs/cgroup/memory/memory.usage_in_bytes": "1048576\n",
        },
    )
    found = locate_cgroup("self", str(tmp_path))
    assert found.version == 1
    assert found.dir == str(tmp_path / "sys/fs/cgroup/memory")


def test_locate_v1_on_a_host_resolves_the_path_under_the_mount(tmp_path):
    mounts = "43 34 0:38 / /sys/fs/cgroup/memory rw - cgroup cgroup rw,memory\n"
    write_tree(
        tmp_path,
        {
            "proc/self/cgroup": "12:memory:/docker/abc\n",
            "proc/self/mountinfo": mounts,
            "sys/fs/cgroup/memory/docker/abc/memory.usage_in_bytes": "1\n",
            "sys/fs/cgroup/memory/memory.usage_in_bytes": "2\n",
        },
    )
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(tmp_path / "sys/fs/cgroup/memory/docker/abc")


def test_locate_without_proc_returns_none(tmp_path):
    assert locate_cgroup("self", str(tmp_path)) is None


@pytest.fixture
def reads(monkeypatch):
    """Every path that locate_cgroup reads as text."""
    seen = []
    real = probes._read_text

    def recording(path):
        seen.append(os.path.relpath(path, "/"))
        return real(path)

    monkeypatch.setattr(probes, "_read_text", recording)
    return seen


ME = f"1\n{os.getpid()}\n77\n"
NOT_ME = "99999998\n99999999\n"  # above the largest process id a kernel hands out
# A mount table that would send the search to the wrong place, if it were read.
WRONG_MOUNTS = "35 25 0:30 / /somewhere/else rw - cgroup2 cgroup2 rw\n"


def test_locate_v2_container_at_the_standard_mount_never_reads_mountinfo(tmp_path, reads):
    write_tree(tmp_path, {"proc/self/cgroup": "0::/\n", "proc/self/mountinfo": WRONG_MOUNTS})
    root = tmp_path / "sys/fs/cgroup"
    write_tree(root, {**v2_files(), "cgroup.controllers": "memory pids\n", "cgroup.procs": ME})
    found = locate_cgroup("self", str(tmp_path))
    assert found.version == 2 and found.dir == str(root) and found.own is True
    assert not any(path.endswith("mountinfo") for path in reads)


def test_locate_v2_host_at_the_standard_mount_never_reads_mountinfo(tmp_path, reads):
    leaf = "user.slice/user-1000.slice/session-3.scope"
    write_tree(tmp_path, {"proc/self/cgroup": f"0::/{leaf}\n", "proc/self/mountinfo": ""})
    root = tmp_path / "sys/fs/cgroup"
    write_tree(root, {"cgroup.controllers": "memory\n", "cgroup.procs": "1\n2\n"})
    write_tree(root / leaf, {**v2_files(), "cgroup.procs": ME})
    write_tree(root / "user.slice", v2_files(limit="max"))
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(root / leaf) and found.own is True
    assert found.ancestors == [str(root / "user.slice")]
    assert found.whole is True and found.describe()["whole"] is True
    assert not any(path.endswith("mountinfo") for path in reads)


def test_locate_v2_mount_that_shows_only_the_own_subtree(tmp_path, reads):
    # No cgroup namespace: the path is the full one, the mount shows the container's part.
    write_tree(tmp_path, {"proc/self/cgroup": "0::/kubepods/pod1/ctr\n"})
    root = tmp_path / "sys/fs/cgroup"
    write_tree(root, {**v2_files(), "cgroup.controllers": "memory\n", "cgroup.procs": ME})
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(root) and found.own is True
    assert not any(path.endswith("mountinfo") for path in reads)


def test_locate_v2_root_cgroup_is_settled_without_mountinfo(tmp_path, reads):
    write_tree(
        tmp_path,
        {
            "proc/self/cgroup": "0::/\n",
            "sys/fs/cgroup/cgroup.controllers": "memory\n",
            "sys/fs/cgroup/cgroup.procs": ME,
        },
    )
    assert locate_cgroup("self", str(tmp_path)) is None
    assert not any(path.endswith("mountinfo") for path in reads)


def test_locate_v1_at_the_standard_mount_never_reads_mountinfo(tmp_path, reads):
    top = tmp_path / "sys/fs/cgroup/memory"
    write_tree(tmp_path, {"proc/self/cgroup": "12:memory:/docker/abc\n0::/docker/abc\n"})
    # In a container the mount shows the container's own cgroup.
    write_tree(top, {"memory.usage_in_bytes": "1048576\n", "cgroup.procs": ME})
    found = locate_cgroup("self", str(tmp_path))
    assert found.version == 1 and found.dir == str(top)
    # On a host the cgroup is a directory below the mount.
    write_tree(top, {"cgroup.procs": "1\n"})
    write_tree(top / "docker/abc", {"memory.usage_in_bytes": "5\n", "cgroup.procs": ME})
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(top / "docker/abc")
    assert not any(path.endswith("mountinfo") for path in reads)


def test_locate_asks_mountinfo_when_no_standard_directory_lists_the_process(tmp_path, reads):
    mounts = "35 25 0:30 /kubepods/pod1 /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"
    write_tree(
        tmp_path,
        {"proc/self/cgroup": "0::/kubepods/pod1/ctr\n", "proc/self/mountinfo": mounts},
    )
    root = tmp_path / "sys/fs/cgroup"
    # Process ids that no process has, this test included: in a container it can be pid 1.
    write_tree(root, {**v2_files(), "cgroup.controllers": "memory\n", "cgroup.procs": NOT_ME})
    write_tree(root / "ctr", {**v2_files(), "cgroup.procs": NOT_ME})
    found = locate_cgroup("self", str(tmp_path))
    assert found.dir == str(root / "ctr") and found.ancestors == [str(root)]
    assert any(path.endswith("mountinfo") for path in reads)


def test_locate_refuses_a_path_that_climbs_out_of_the_mount(tmp_path):
    write_tree(tmp_path, {"proc/self/cgroup": "0::/../other\n"})
    root = tmp_path / "sys/fs/cgroup"
    write_tree(root, {**v2_files(), "cgroup.controllers": "memory\n", "cgroup.procs": ME})
    write_tree(tmp_path / "sys/fs/other", {**v2_files(), "cgroup.procs": ME})
    assert locate_cgroup("self", str(tmp_path)).dir == str(root)


@pytest.mark.parametrize(
    "version, top, path, covered",
    [
        (2, "/user.slice/a.scope", "/user.slice/a.scope", True),
        (2, "/user.slice/a.scope", "/user.slice/a.scope/below", True),
        (2, "/user.slice/a.scope", "/user.slice/a.scope2", False),
        (2, "/user.slice/a.scope", "/system.slice/run-r1.scope", False),
        (2, "/user.slice/a.scope", "/user.slice", False),
        # In a cgroup namespace, the own cgroup is the top, and what is outside has a "..".
        (2, "/", "/", True),
        (2, "/", "/below", True),
        (2, "/", "/../other", False),
        (2, "/../other", "/../other/below", True),
        (1, "/docker/abc", "/docker/abc", True),
        (1, "/docker/abc", "/docker/abc/below", False),  # v1 counts one cgroup alone
    ],
)
def test_which_cgroups_the_numbers_of_one_include(version, top, path, covered):
    assert Cgroup(version, top, "/somewhere").covers(path) is covered


def test_a_cgroup_whose_numbers_come_from_its_parent_covers_that_one(tmp_path):
    write_tree(tmp_path, {"proc/self/cgroup": "0::/a/b/c\n", "proc/self/mountinfo": V2_HOST_MOUNT})
    (tmp_path / "sys/fs/cgroup/a/b/c").mkdir(parents=True)
    write_tree(tmp_path / "sys/fs/cgroup/a", v2_files())
    found = locate_cgroup("self", str(tmp_path))
    assert found.top == "/a" and found.path == "/a/b/c"
    assert found.covers("/a/other") and not found.covers("/b")


@pytest.mark.parametrize(
    "own, shown, apart",
    [
        ("0::/a.scope\n", "0::/a.scope\n", None),
        ("0::/a.scope\n", "0::/a.scope/below\n", None),
        ("0::/a.scope\n", "0::/system.slice/run-r1.scope\n", "/system.slice/run-r1.scope"),
        # A process that has just ended is still in its cgroup, and that can be gone by then.
        ("0::/a.scope\n", "0::/run-r1.scope (deleted)\n", "/run-r1.scope"),
        ("0::/a.scope\n", None, None),
        ("9:memory:/a\n0::/\n", "9:memory:/b\n0::/\n", "/b"),
        ("9:memory:/a\n0::/\n", "9:memory:/\n0::/\n", None),  # v1 shows the root at the end
    ],
)
def test_the_cgroup_of_a_command_that_has_moved_to_another_one(
    tmp_path, monkeypatch, own, shown, apart
):
    write_tree(tmp_path, {"proc/self/cgroup": own, "proc/self/mountinfo": ""})
    if own.startswith("0"):
        write_tree(tmp_path / "sys/fs/cgroup", {"cgroup.controllers": "memory\n"})
        write_tree(tmp_path / "sys/fs/cgroup/a.scope", {**v2_files(), "cgroup.procs": ME})
    else:
        files = {"memory.usage_in_bytes": "5\n", "cgroup.procs": ME}
        write_tree(tmp_path / "sys/fs/cgroup/memory/a", files)
    if shown is not None:
        write_tree(tmp_path / "proc/100", {"cgroup": shown})
    monkeypatch.setattr(sys, "platform", "linux")
    probe = Probe(root=str(tmp_path))
    assert probe.sample(100).get("apart") == apart
    assert probe.whereabouts_at_the_end(100) == ({"apart": apart} if apart else {})
    probe.close()


@pytest.fixture
def command_100(tmp_path, monkeypatch):
    """A Linux machine with whykilled and its command, process 100, in the cgroup /a.scope."""
    write_tree(
        tmp_path,
        {
            "proc/self/cgroup": "0::/a.scope\n",
            "proc/100/cgroup": "0::/a.scope\n",
            "proc/vmstat": "oom_kill 7\n",
            "sys/fs/cgroup/cgroup.controllers": "memory\n",
        },
    )
    files = {**v2_files(), "cgroup.procs": f"{ME}100\n", "memory.events": "oom_kill 2\n"}
    write_tree(tmp_path / "sys/fs/cgroup/a.scope", files)
    monkeypatch.setattr(sys, "platform", "linux")
    probe = Probe(root=str(tmp_path))
    yield tmp_path, probe
    probe.close()


def moves(root: Path) -> None:
    write_tree(root, {"proc/100/cgroup": "0::/b.scope\n"})
    write_tree(root / "sys/fs/cgroup/a.scope", {"cgroup.procs": ME})


def test_a_command_that_moves_is_looked_for_less_and_less_often(command_100, monkeypatch):
    root, probe = command_100
    now, looks = 0.0, []
    monkeypatch.setattr(probes.time, "monotonic", lambda: now)
    listed = probes._listed
    monkeypatch.setattr(probes, "_listed", lambda *a: looks.append(now) or listed(*a))
    # While the command is in whykilled's cgroup, this file is not read at all. The kernel can
    # take many seconds for it, and until then whykilled passed no signal on.
    (root / "proc/100/cgroup").unlink()
    (root / "proc/100/cgroup").mkdir()
    while now < 40:
        assert "apart" not in probe.sample(100)
        now += 0.5
    assert looks == [0, 0.5, 1.5, 3.5, 7.5, 15.5, 31.5]
    (root / "proc/100/cgroup").rmdir()
    moves(root)
    while "apart" not in (sample := probe.sample(100)):
        now += 0.5
    assert (sample["apart"], now) == ("/b.scope", 63.5)


def counts(root: Path, machine: int, job: int) -> None:
    write_tree(root, {"proc/vmstat": f"oom_kill {machine}\n"})
    write_tree(root / "sys/fs/cgroup/a.scope", {"memory.events": f"oom_kill {job}\n"})


@pytest.mark.parametrize("moved", [True, False])
@pytest.mark.parametrize(
    "machine, job, seen, looked_up",
    [
        (8, 2, False, True),  # an OOM kill somewhere else, perhaps of the command
        (8, 2, True, True),  # the last sample has it already
        (8, 3, False, False),  # one of whykilled's own cgroup
        (8, 3, True, False),
        (9, 3, False, True),  # one of each
        (7, 2, False, False),  # none: it does not matter where the command was
    ],
)
def test_the_cgroup_of_a_command_that_has_ended_is_read_after_a_foreign_oom_kill(
    command_100, machine, job, seen, looked_up, moved
):
    root, probe = command_100
    probe.sample(100)
    if moved:
        moves(root)
    counts(root, machine, job)
    if seen:
        probe.sample(100)
    found = {"apart": "/b.scope"} if moved else {"within": True}
    assert probe.whereabouts_at_the_end(100) == (found if looked_up else {})


@pytest.mark.parametrize("moved", [True, False])
def test_the_cgroup_of_a_command_that_is_dying_is_read_after_a_foreign_oom_kill(command_100, moved):
    # A process that was killed can take seconds to be gone. When the kernel kills one of
    # another cgroup in that time, the report took that for the end of the command.
    root, probe = command_100
    probe.sample(100)
    if moved:
        moves(root)
    write_tree(root, {"proc/100/status": "SigPnd:\t0000000000000100\n"})
    counts(root, 8, 2)
    sample = probe.sample(100)
    assert sample["dying"] is True
    assert (sample.get("apart"), sample.get("within")) == (
        ("/b.scope", None) if moved else (None, True)
    )
    # A large process takes more than one sample to be gone. "within" is said once, with the
    # kill, and the other cgroup with each sample and with the end.
    after = probe.sample(100)
    assert "within" not in after and after.get("apart") == ("/b.scope" if moved else None)
    assert probe.whereabouts_at_the_end(100) == ({"apart": "/b.scope"} if moved else {})


def test_a_command_that_ends_is_not_taken_back_to_the_root_of_cgroup_v1(tmp_path, monkeypatch):
    now = 0.0
    monkeypatch.setattr(probes.time, "monotonic", lambda: now)
    monkeypatch.setattr(sys, "platform", "linux")
    write_tree(tmp_path, {"proc/self/cgroup": "9:memory:/a\n0::/\n", "proc/self/mountinfo": ""})
    files = {"memory.usage_in_bytes": "5\n", "cgroup.procs": ME}
    write_tree(tmp_path / "sys/fs/cgroup/memory/a", files)
    write_tree(tmp_path, {"proc/100/cgroup": "9:memory:/b\n0::/\n"})
    probe = Probe(root=str(tmp_path))
    assert probe.sample(100)["apart"] == "/b"
    for shown in ("9:memory:/\n0::/\n", ""):  # the kernel frees its memory, and then it is gone
        now += 60
        write_tree(tmp_path, {"proc/100/cgroup": shown})
        assert probe.sample(100)["apart"] == "/b"
    assert probe.whereabouts_at_the_end(100) == {"apart": "/b"}
    probe.close()


def test_an_oom_kill_between_the_readings_of_the_cgroup_and_of_the_machine(
    command_100, monkeypatch
):
    root, probe = command_100
    probe.sample(100)
    write_tree(root, {"proc/100/status": "SigPnd:\t0000000000000100\n"})
    read = probes.read_host_linux

    def killed_just_now(where: str) -> dict:
        counts(root, 8, 3)
        return read(where)

    monkeypatch.setattr(probes, "read_host_linux", killed_just_now)
    sample = probe.sample(100)
    assert (sample["host"]["oom_kill"], sample["cg"]["ev"]["oom_kill"]) == (8, 3)
    assert sample["dying"] is True and "within" not in sample
    assert probe.whereabouts_at_the_end(100) == {}


def test_a_cgroup_that_the_user_has_named_is_the_one_to_go_by(tmp_path, monkeypatch):
    write_tree(tmp_path / "job", v2_files())
    write_tree(tmp_path, {"proc/self/cgroup": "0::/a\n", "proc/100/cgroup": "0::/b\n"})
    monkeypatch.setattr(sys, "platform", "linux")
    probe = Probe(cgroup_dir=str(tmp_path / "job"), root=str(tmp_path))
    assert probe.cgroup.source == "override" and "apart" not in probe.sample(100)
    assert probe.whereabouts_at_the_end(100) == {}
    probe.close()


def test_kept_files_are_opened_once_and_read_anew(tmp_path, monkeypatch):
    opened, real = [], os.open
    monkeypatch.setattr(os, "open", lambda path, *how: opened.append(path) or real(path, *how))
    paths = [str(tmp_path / name) for name in ("first", "second", "third")]
    for path in paths:
        Path(path).write_text("1\n")
    files = probes.KeptFiles(2)
    for text in ("1\n", "22\n", "3 " * 30_000, ""):
        for path in paths:
            Path(path).write_text(text)
        assert [files.read(path) for path in paths] == [text] * 3
    assert opened == [*paths, *paths[2:] * 3]  # there was no room for the third one
    opened.clear()

    # The cgroup is gone, and later there is another one with that name.
    def gone(*args):
        raise OSError(errno.ENODEV, os.strerror(errno.ENODEV))

    with monkeypatch.context() as patch:
        patch.setattr(os, "pread", gone)
        assert files.read(paths[0]) is None
    assert list(files.fds) == [paths[1]]
    assert files.read(paths[0]) == "" and opened == paths[:1]
    held = list(files.fds.values())
    files.close()
    for fd in held:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_a_file_that_the_kernel_does_not_have_is_looked_for_once(tmp_path, monkeypatch):
    # To look for one waits as long as to open one. Docker Desktop has no memory.pressure, and
    # Linux before 5.19 no memory.peak.
    opened, real, real_read = [], os.open, os.pread
    monkeypatch.setattr(os, "open", lambda path, *how: opened.append(path) or real(path, *how))
    none, off = str(tmp_path / "none"), str(tmp_path / "off")
    Path(off).write_text("1\n")

    def not_supported(*args):  # memory.pressure, where the kernel was started with psi=0
        raise OSError(errno.EOPNOTSUPP, os.strerror(errno.EOPNOTSUPP))

    monkeypatch.setattr(os, "pread", not_supported)
    for most in (2, 0):
        files, opened[:] = probes.KeptFiles(most), []
        assert [files.read(path) for path in (none, off, none, off)] == [None] * 4
        assert opened == [none, off] and not files.fds
    # One that was there can come back with its cgroup.
    monkeypatch.setattr(os, "pread", real_read)
    files = probes.KeptFiles(2)
    assert files.read(off) == "1\n"
    monkeypatch.setattr(os, "pread", not_supported)
    os.rename(off, none)
    assert files.read(off) is files.read(off) is None
    os.rename(none, off)
    monkeypatch.setattr(os, "pread", real_read)
    assert files.read(off) == "1\n"
    files.close()


@pytest.mark.parametrize("most", [2, 0])
def test_a_file_is_not_given_up_for_an_error_that_passes(tmp_path, monkeypatch, most):
    path = tmp_path / "memory.events"
    path.write_text("oom_kill 0\n")
    files, real, closed = probes.KeptFiles(most), (os.open, os.pread, os.close), []

    def fails(*args):
        raise OSError(errno.EMFILE, os.strerror(errno.EMFILE))

    monkeypatch.setattr(os, "close", lambda fd: closed.append(fd) or real[2](fd))
    for name, what in (("open", real[0]), ("pread", real[1])):
        monkeypatch.setattr(os, name, fails)
        assert files.read(str(path)) is None
        monkeypatch.setattr(os, name, what)
        assert files.read(str(path)) == "oom_kill 0\n"
    files.close()
    assert len(closed) == (2 if most else 3)  # each that was opened


def test_a_sample_opens_no_file_of_the_cgroup_again(tmp_path, monkeypatch):
    # That took over a second on a machine where other containers were made and removed.
    monkeypatch.setattr(sys, "platform", "linux")
    write_tree(tmp_path / "pod/job", v2_files(oom_kill=0))
    write_tree(tmp_path / "pod", {"memory.events": "oom 0\noom_kill 0\n"})
    write_tree(tmp_path, {"proc/vmstat": "oom_kill 0\n"})
    probe = Probe(cgroup_dir=str(tmp_path / "pod/job"), root=str(tmp_path))
    probe.parents = [str(tmp_path / "pod/memory.events")]
    probe.environment()
    opened, real = [], os.open
    monkeypatch.setattr(os, "open", lambda path, *how: opened.append(path) or real(path, *how))
    write_tree(tmp_path / "pod/job", v2_files(current=7 * MIB, oom_kill=1))
    write_tree(tmp_path / "pod", {"memory.events": "oom 1\noom_kill 1\n"})
    sample = probe.sample(100)
    assert sample["cg"]["cur"] == 7 * MIB and sample["cg"]["ev"]["oom_kill"] == 1
    assert sample["above"] == [1] and probe.oom_counts() == [1, 0]
    assert not (tmp_path / "pod/job/memory.peak").exists()
    assert not [path for path in opened if str(tmp_path / "pod") in str(path)]
    probe.close()
    assert not probe.files.fds


def test_the_counts_of_oom_kills_at_one_moment(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    write_tree(tmp_path, {"proc/vmstat": "nr_free_pages 5\noom_kill 7\n"})
    write_tree(tmp_path / "two", v2_files(oom_kill=3))
    write_tree(tmp_path / "one", {"memory.usage_in_bytes": "5\n"})
    write_tree(tmp_path / "one", {"memory.oom_control": "oom_kill_disable 0\nunder_oom 0\n"})
    for name, count in (("two", 3), ("one", None), ("none", None)):  # one: Linux before 4.13
        probe = Probe(cgroup_dir=str(tmp_path / name), root=str(tmp_path))
        assert probe.oom_counts() == [count, 7]
        probe.close()
    write_tree(tmp_path / "one", {"memory.oom_control": "under_oom 0\noom_kill 2\n"})
    probe = Probe(cgroup_dir=str(tmp_path / "one"), root=str(tmp_path))
    assert probe.oom_counts() == [2, 7]
    monkeypatch.setattr(sys, "platform", "freebsd14")
    assert Probe(root=str(tmp_path)).oom_counts() == [None, None]


def test_the_clocks_to_compare_the_kernel_log_with(monkeypatch):
    clocks = {1: 5000.1234, 4: 5000.1235, 7: 5000.1235}
    monkeypatch.setattr(probes.time, "CLOCK_MONOTONIC", 1, raising=False)
    monkeypatch.setattr(probes.time, "CLOCK_MONOTONIC_RAW", 4, raising=False)
    monkeypatch.setattr(probes.time, "CLOCK_BOOTTIME", 7, raising=False)
    monkeypatch.setattr(probes.time, "clock_gettime", clocks.__getitem__)
    assert read_clocks() == {"mono": 5000.123, "drift": 0.0}
    clocks[7] += 3600.0
    clocks[4] -= 0.25
    assert read_clocks() == {"mono": 5000.123, "drift": -0.25, "slept": 3600.0}
    monkeypatch.delattr(probes.time, "CLOCK_BOOTTIME")  # as on macOS, or with an old Python
    assert read_clocks() == {}


def test_an_absolute_path_without_dots_leads_to_the_same_folder(tmp_path, monkeypatch):
    # os.path.abspath() drops link/.. as text, and so does Python with what is in PYTHONPATH.
    top = tmp_path.resolve()
    (top / "there" / "deep").mkdir(parents=True)
    (top / "link").symlink_to("there/deep")
    for given in ("link/..", "link/../deep", "link/../../there/deep/../deep", "there/.."):
        path = absolute_path(top / given)
        assert os.path.samefile(path, top / given) and str(path) == os.path.abspath(path)
    monkeypatch.chdir(top / "link")
    assert absolute_path("../new/folder") == top / "there" / "new" / "folder"
    # Without them it stays as it is. In a container that can be the only path there is.
    assert (
        absolute_path(top / "link") == top / "link" and absolute_path("a") == top / "there/deep/a"
    )


def test_cgroup_from_dir(tmp_path):
    assert cgroup_from_dir(str(tmp_path)) is None
    write_tree(tmp_path / "two", v2_files())
    write_tree(tmp_path / "one", {"memory.usage_in_bytes": "5\n"})
    assert cgroup_from_dir(str(tmp_path / "two")).version == 2
    assert cgroup_from_dir(str(tmp_path / "one")).version == 1
    assert cgroup_from_dir(str(tmp_path / "two")).source == "override"
    # link/.. is the folder above the one that the link leads to.
    (tmp_path / "one" / "deep").mkdir()
    (tmp_path / "two" / "link").symlink_to(tmp_path / "one" / "deep")
    found = cgroup_from_dir(str(tmp_path / "two/link/.."))
    assert (found.version, found.dir) == (1, str(tmp_path.resolve() / "one"))


# ----------------------------------------------------------------------- reading a cgroup


def test_read_cgroup_v2(tmp_path):
    write_tree(tmp_path, v2_files(current=200 * MIB, oom=1, oom_kill=2, hits=31, peak=250 * MIB))
    reading = read_cgroup(Cgroup(2, "/", str(tmp_path)))
    assert reading["cur"] == 200 * MIB and reading["peak"] == 250 * MIB
    assert reading["max"] == 256 * MIB and reading["swap"] == 0
    assert reading["ev"] == {
        "low": 0,
        "high": 0,
        "max": 31,
        "oom": 1,
        "oom_kill": 2,
        "oom_group_kill": 0,
    }
    assert reading["anon"] == 194 * MIB and reading["file"] == 4 * MIB
    assert reading["psi"] == 1.5 and reading["psi_full"] == 0.75


def test_read_cgroup_v2_unlimited_and_missing_files(tmp_path):
    write_tree(tmp_path, {"memory.current": "4096\n", "memory.max": "max\n"})
    reading = read_cgroup(Cgroup(2, "/", str(tmp_path)))
    assert reading == {"cur": 4096, "max": None}  # "max" is known to be unlimited
    os.remove(tmp_path / "memory.max")
    assert "max" not in read_cgroup(Cgroup(2, "/", str(tmp_path)))  # unknown, not unlimited


def test_read_cgroup_v1(tmp_path):
    write_tree(
        tmp_path,
        {
            "memory.usage_in_bytes": f"{200 * MIB}\n",
            "memory.max_usage_in_bytes": f"{256 * MIB}\n",
            "memory.limit_in_bytes": f"{256 * MIB}\n",
            "memory.memsw.usage_in_bytes": f"{210 * MIB}\n",
            "memory.failcnt": "17\n",
            "memory.oom_control": "oom_kill_disable 0\nunder_oom 0\noom_kill 1\n",
            "memory.stat": f"cache 100\nrss 200\ntotal_cache {4 * MIB}\ntotal_rss {190 * MIB}\n"
            "total_shmem 0\n",
            "memory.swappiness": "60\n",
        },
    )
    group = Cgroup(1, "/docker/abc", str(tmp_path))
    reading = read_cgroup(group)
    assert reading["cur"] == 200 * MIB and reading["peak"] == 256 * MIB
    assert reading["max"] == 256 * MIB and reading["swap"] == 10 * MIB
    assert reading["ev"] == {"max": 17, "oom_kill": 1}
    assert reading["under_oom"] == 0
    assert reading["anon"] == 190 * MIB and reading["file"] == 4 * MIB
    assert read_cgroup_static(group) == {"swappiness": 60}


def test_read_cgroup_v1_treats_the_huge_default_as_no_limit(tmp_path):
    write_tree(
        tmp_path,
        {"memory.usage_in_bytes": "1\n", "memory.limit_in_bytes": "9223372036854771712\n"},
    )
    assert read_cgroup(Cgroup(1, "/", str(tmp_path)))["max"] is None


def test_read_cgroup_static_v2(tmp_path):
    write_tree(tmp_path, v2_files())
    static = read_cgroup_static(Cgroup(2, "/", str(tmp_path)))
    assert static == {"high": None, "swap_max": 0, "oom_group": 0}


@pytest.mark.parametrize("alone, hits", [(1, 1), (0, 3)])
def test_a_parent_cgroup_is_read_without_the_cgroups_below_it_if_it_can_be(
    tmp_path, monkeypatch, alone, hits
):
    pod, job = tmp_path / "pod", tmp_path / "pod" / "job"
    write_tree(pod, {**v2_files(limit=512 * MIB, oom=3, oom_kill=3), "memory.oom.group": "1\n"})
    if alone:  # from Linux 5.2 on
        write_tree(pod, {"memory.events.local": "low 0\nhigh 0\nmax 9\noom 1\noom_kill 0\n"})
    write_tree(job, v2_files())
    cgroup = Cgroup(2, "/pod/job", str(job), ancestors=[str(pod)])
    monkeypatch.setattr("whykilled.probes.locate_cgroup", lambda pid, root: cgroup)
    monkeypatch.setattr(sys, "platform", "linux")
    probe = Probe(root=str(tmp_path))
    (row,) = probe.static()["parents"]
    assert row == {"dir": str(pod), "alone": alone, "max": 512 * MIB, "oom_group": 1}
    assert probe.environment()["above"] == [hits]
    probe.close()


# /proc/PID/status as Linux 6.5 showed it: alive, just sent SIGKILL, and killed but not
# waited for yet. The signals are masks: SIGKILL is number 9, so bit 8.
STATUS = (
    "Name:\tpython\nState:\t{}\nSigPnd:\t{:016x}\nShdPnd:\t{:016x}\nSigBlk:\t0000000000000100\n"
)


@pytest.mark.parametrize(
    "state, thread, shared, dying",
    [
        ("S (sleeping)", 0, 0, False),
        ("R (running)", 0x100, 0x100, True),
        ("D (disk sleep)", 0, 0x100, True),
        ("Z (zombie)", 0, 0x100, True),
        ("Z (zombie)", 0, 0, False),  # it ended by itself, or by another signal
        ("S (sleeping)", 0, 0x4000, False),  # SIGTERM, not taken yet
    ],
)
def test_read_dying(tmp_path, state, thread, shared, dying):
    write_tree(tmp_path, {"proc/41/status": STATUS.format(state, thread, shared)})
    assert read_dying(41, str(tmp_path)) is dying


def test_read_dying_of_a_process_that_cannot_be_read(tmp_path):
    assert read_dying(41, str(tmp_path)) is None
    write_tree(tmp_path, {"proc/41/status": "Name:\tpython\n"})
    assert read_dying(41, str(tmp_path)) is None


def oom_counters(cg=0, host=0):
    return {
        "cg/memory.events": f"low 0\nhigh 0\nmax 0\noom {cg}\noom_kill {cg}\n",
        "proc/vmstat": f"nr_free_pages 5\noom_kill {host}\n",
    }


@pytest.mark.skipif(sys.platform != "linux", reason="the Linux side of the probe")
@pytest.mark.parametrize("where", ["cg", "host"])
def test_a_sample_that_shows_an_oom_kill_says_whether_it_hit_the_command(tmp_path, where):
    alive, killed = STATUS.format("S (sleeping)", 0, 0), STATUS.format("R (running)", 0, 0x100)
    write_tree(tmp_path, {**v2_files_below("cg"), **oom_counters(), "proc/41/status": alive})
    probe = Probe(cgroup_dir=str(tmp_path / "cg"), root=str(tmp_path))
    try:
        probe.environment()  # the baseline
        assert "dying" not in probe.sample(41)  # no counter rose, so nothing is asked
        write_tree(tmp_path, oom_counters(**{where: 1}))
        assert probe.sample(41)["dying"] is False
        write_tree(tmp_path, {"proc/41/status": killed})
        assert "dying" not in probe.sample(41)  # it did not rise again
        write_tree(tmp_path, oom_counters(**{where: 2}))
        assert probe.sample(41)["dying"] is True
    finally:
        probe.close()


# ------------------------------------------------------------------------------- /proc


def test_read_host_linux(tmp_path):
    write_tree(
        tmp_path,
        {
            "proc/meminfo": "MemTotal:       16000000 kB\nMemFree:  100 kB\n"
            "MemAvailable:    4000000 kB\nSwapTotal:       2000000 kB\nSwapFree: 500000 kB\n",
            "proc/vmstat": "nr_free_pages 5\noom_kill 3\npgfault 9\n",
            "proc/pressure/memory": "some avg10=7.00 avg60=1.00 avg300=0.00 total=5\n"
            "full avg10=2.00 avg60=0.00 avg300=0.00 total=1\n",
        },
    )
    assert read_host_linux(str(tmp_path)) == {
        "total": 16000000 * 1024,
        "avail": 4000000 * 1024,
        "swap_total": 2000000 * 1024,
        "swap_free": 500000 * 1024,
        "oom_kill": 3,
        "psi": 7.0,
    }


def test_read_host_linux_with_nothing_readable(tmp_path):
    assert read_host_linux(str(tmp_path)) == {}


def test_read_tree_linux_sums_the_descendants(tmp_path):
    page = os.sysconf("SC_PAGE_SIZE")
    write_tree(
        tmp_path,
        {
            "proc/10/statm": "5000 1000 300 1 0 800 0\n",
            "proc/10/comm": "python\n",
            "proc/10/task/10/children": "11 12 \n",
            "proc/10/task/15/children": "13\n",
            "proc/11/statm": "900 400 1 1 0 1 0\n",
            "proc/11/comm": "worker-a\n",
            "proc/11/task/11/children": "\n",
            "proc/12/statm": "900 2000 1 1 0 1 0\n",
            "proc/12/comm": "worker-b\n",
            "proc/12/task/12/children": "",
            "proc/13/statm": "900 50 1 1 0 1 0\n",
            "proc/13/comm": "sh\n",
            # pid 14 is listed nowhere, and pid 99 exited between the two reads
            "proc/14/statm": "900 9999 1 1 0 1 0\n",
        },
    )
    tree = read_tree_linux(10, str(tmp_path))
    assert tree["n"] == 4
    assert tree["mem"] == (1000 + 400 + 2000 + 50) * page
    assert tree["child"] == 1000 * page
    assert tree["top"] == [
        [12, 2000 * page, "worker-b"],
        [10, 1000 * page, "python"],
        [11, 400 * page, "worker-a"],
    ]


def test_read_tree_linux_single_process_and_missing_process(tmp_path):
    write_tree(tmp_path, {"proc/10/statm": "5 7 1 1 0 1 0\n"})
    tree = read_tree_linux(10, str(tmp_path))
    assert tree["n"] == 1 and "top" not in tree
    assert read_tree_linux(11, str(tmp_path)) == {}


def test_a_tree_with_more_processes_than_are_counted_says_so(tmp_path):
    page = os.sysconf("SC_PAGE_SIZE")
    files = {"proc/10/statm": "5 7 1 1 0 1 0\n"}
    files["proc/10/task/10/children"] = " ".join(str(100 + i) for i in range(5))
    files.update({f"proc/{100 + i}/statm": "5 2 1 1 0 1 0\n" for i in range(5)})
    write_tree(tmp_path, files)
    whole = read_tree_linux(10, str(tmp_path), limit=6)
    assert (whole["n"], whole["mem"]) == (6, 17 * page) and "more" not in whole
    some = read_tree_linux(10, str(tmp_path), limit=4)
    assert (some["n"], some["child"], some["more"]) == (4, 7 * page, True)


@pytest.mark.skipif(not LINUX, reason="other systems do not show the limits of a process")
def test_exit_readings_hold_the_limits_of_the_process():
    proc = subprocess.Popen(["sh", "-c", "ulimit -s 4096; ulimit -v 9000000; ulimit -t 77; exit 3"])
    # Not waited for: it stays there as a zombie, as it does for whykilled.
    os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
    found = exit_readings(proc.pid)
    assert found.pop("cpu") < 5
    assert found == {"cpu_limit": 77, "as_limit": 9000000 << 10, "stack_limit": 4096 << 10}
    assert proc.wait() == 3


def test_libc_version_is_that_of_glibc_or_none():
    version = libc_version()
    assert version is None or re.fullmatch(r"glibc \d+\.\d+.*", version)
    assert version is None or LINUX


# ---------------------------------------------------------------------------- kernel log


def test_kernel_log_reads_only_oom_lines(tmp_path):
    # A regular file stands in for /dev/kmsg: each read returns what is left of it.
    path = tmp_path / "kmsg"
    path.write_bytes(b"")
    log = KernelLog(str(path))
    assert log.readable and log.read_new() == []
    with open(path, "a") as fh:
        fh.write(f"6,1,2500000,-;{OOM_LINE}\n")
    assert log.read_new() == [(2.5, OOM_LINE)]
    with open(path, "a") as fh:
        fh.write("6,2,2,-;eth0: link up\n")
    assert log.read_new() == []
    log.close()
    assert not log.readable


def test_kernel_log_can_start_in_the_past(tmp_path):
    path = tmp_path / "kmsg"
    path.write_text(f"6,1,1,-;{OOM_LINE}\n")
    log = KernelLog(str(path))
    assert log.read_new() == []
    log.close()
    log = KernelLog(str(path), past=True)
    assert log.read_new() == [(1e-06, OOM_LINE)]
    log.close()


def test_kernel_log_that_cannot_be_opened(tmp_path):
    log = KernelLog(str(tmp_path / "missing"))
    assert not log.readable and log.error
    assert log.read_new() == []


# ------------------------------------------------------------------------------- bundle


def test_probe_with_a_cgroup_override(tmp_path):
    write_tree(tmp_path, v2_files(current=64 * MIB))
    probe = Probe(cgroup_dir=str(tmp_path))
    try:
        assert probe.cgroup is not None and probe.cgroup.source == "override"
        sample = probe.sample(os.getpid())
        assert sample["cg"]["cur"] == 64 * MIB and sample["cg"]["max"] == 256 * MIB
        assert sample["mem"] > 1 * MIB  # this test process
        assert probe.static()["swap_max"] == 0
    finally:
        probe.close()


def test_probe_notes_a_useless_override(tmp_path):
    probe = Probe(cgroup_dir=str(tmp_path))
    try:
        assert probe.cgroup is None
        assert any("no cgroup memory files" in note for note in probe.notes)
    finally:
        probe.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="libproc is macOS only")
def test_mac_probe_reads_this_process_and_the_host():
    mac = probes.MacProbe()
    resident, footprint = mac.memory(os.getpid())
    assert resident > 1 * MIB and footprint > 1 * MIB
    assert mac.memory(2**30) is None
    host = mac.host()
    assert host["total"] > 1 * GIB
    assert host["pressure"] in (1, 2, 4)
    tree = mac.tree(os.getpid())
    assert tree["n"] >= 1 and tree["mem"] >= tree["child"] > 0
    with subprocess.Popen(["sleep", "60"]) as one, subprocess.Popen(["sleep", "60"]) as two:
        try:
            whole, some = mac.tree(os.getpid()), mac.tree(os.getpid(), limit=2)
        finally:
            one.kill()
            two.kill()
    assert whole["n"] >= 3 and "more" not in whole
    assert (some["n"], some["more"]) == (2, True)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a real /proc")
def test_linux_readers_against_the_real_proc():
    tree = read_tree_linux(os.getpid())
    assert tree["n"] >= 1 and tree["mem"] > 1 * MIB
    host = read_host_linux()
    assert host["total"] > 64 * MIB and 0 < host["avail"] <= host["total"]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs a real /sys/fs/cgroup")
def test_the_real_cgroup_is_found_the_same_way_with_and_without_mountinfo(monkeypatch):
    quick = locate_cgroup()
    monkeypatch.setattr(probes, "_at_standard_mounts", lambda *args: (False, None))
    slow = locate_cgroup()
    assert (quick is None) == (slow is None)
    if quick is not None:
        assert (quick.version, quick.dir) == (slow.version, slow.dir)
        assert quick.ancestors == slow.ancestors and quick.whole == slow.whole


# ---------------------------------------------------------------------------------- GPU


def test_nvidia_smi_command(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert probes.nvidia_smi_command(1.0) is None
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    command = probes.nvidia_smi_command(0.01)
    assert command[0] == "/usr/bin/nvidia-smi"
    assert command[-2:] == ["-lms", "100"]  # never faster than ten times a second
    assert "--query-gpu=index,memory.used,memory.total,utilization.gpu" in command
