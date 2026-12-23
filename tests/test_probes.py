"""Readers, against fake /proc and cgroup trees."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys

import pytest

from conftest import GIB, MIB, v2_files, write_tree
from whykilled import probes
from whykilled.probes import (
    KMSG_KILL,
    Cgroup,
    KernelLog,
    Probe,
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
    read_dying,
    read_host_linux,
    read_tree_linux,
)

LINUX = sys.platform.startswith("linux")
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
    message = parse_kmsg(raw)
    assert message.startswith("Memory cgroup out of memory")
    match = KMSG_KILL.search(message)
    assert match.group(1, 2, 3) == ("Memory cgroup out of memory", "4242", "python")
    host_line = "Out of memory: Killed process 77 (leak.py) total-vm:9kB, anon-rss:8kB"
    assert KMSG_KILL.search(host_line).group(1, 2, 3) == ("Out of memory", "77", "leak.py")
    assert parse_kmsg(b"no separator here") is None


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


def test_cgroup_from_dir(tmp_path):
    assert cgroup_from_dir(str(tmp_path)) is None
    write_tree(tmp_path / "two", v2_files())
    write_tree(tmp_path / "one", {"memory.usage_in_bytes": "5\n"})
    assert cgroup_from_dir(str(tmp_path / "two")).version == 2
    assert cgroup_from_dir(str(tmp_path / "one")).version == 1
    assert cgroup_from_dir(str(tmp_path / "two")).source == "override"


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


def test_read_cgroup_static_v2_parents_with_and_without_the_cgroups_below_them(tmp_path):
    pod, job = tmp_path / "pod", tmp_path / "pod" / "job"
    write_tree(pod, {**v2_files(limit=512 * MIB, oom=3, oom_kill=3), "memory.oom.group": "1\n"})
    write_tree(pod, {"memory.events.local": "low 0\nhigh 0\nmax 9\noom 1\noom_kill 0\n"})
    write_tree(job, v2_files())
    (row,) = read_cgroup_static(Cgroup(2, "/pod/job", str(job), ancestors=[str(pod)]))["parents"]
    assert row["ev"]["oom"] == 3 and row["ev"]["oom_kill"] == 3
    assert row["local"] == {"low": 0, "high": 0, "max": 9, "oom": 1, "oom_kill": 0}
    assert row["max"] == 512 * MIB and row["oom_group"] == 1
    os.unlink(pod / "memory.events.local")  # Linux before 5.2
    (row,) = read_cgroup_static(Cgroup(2, "/pod/job", str(job), ancestors=[str(pod)]))["parents"]
    assert "local" not in row and row["ev"]["oom"] == 3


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
        fh.write(f"6,1,1,-;{OOM_LINE}\n")
    assert log.read_new() == [OOM_LINE]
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
    assert log.read_new() == [OOM_LINE]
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
