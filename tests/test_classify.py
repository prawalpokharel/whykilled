"""One test per cause, on records built the way a run would have left them."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import pytest

from conftest import CG1, CG2, GIB, MIB, RecordBuilder, cg, cg_v1, host
from whykilled.classify import MACHINE_PID_NS, TITLES, Diagnosis, classify
from whykilled.probes import pid_space, process_start
from whykilled.record import Frame, PyRecord, Record, StackSample
from whykilled.text import fmt_bytes, fmt_clock, fmt_secs

LIMIT = 256 * MIB
ROOMY = host(8 * GIB)  # a host with half of its 16 GiB available
KILL_UNSEEN = "who sent the SIGKILL"


@pytest.fixture(autouse=True)
def other_machine_s_counters(monkeypatch):
    """The records here are made up. What this machine's kernel has counted is no part of them."""
    monkeypatch.setattr("whykilled.classify.read_host_linux", dict)


def text_of(diagnosis) -> str:
    return "\n".join([diagnosis.summary, *diagnosis.evidence])


def leak(builder, until=10.0, limit=LIMIT, host_reading=ROOMY, make=cg):
    """Samples of a job whose cgroup usage climbs to its limit over `until` seconds."""
    steps = int(until / 0.5)
    for i in range(1, steps + 1):
        usage = int(limit * min(1.0, 0.1 + 0.9 * i / steps))
        builder.sample(i * 0.5, mem=usage - 8 * MIB, cg=make(usage, limit), host=host_reading)
    return builder


def steady(builder, until=10.0, usage=80 * MIB, cgroup=True, host_reading=ROOMY, **cg_more):
    for i in range(1, int(until / 0.5) + 1):
        builder.sample(
            i * 0.5,
            mem=usage - 8 * MIB,
            cg=cg(usage, **cg_more) if cgroup else None,
            host=host_reading,
        )
    return builder


# ------------------------------------------------------------------------------- OOM


def test_cgroup_oom_v2():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY, static={"swap_max": 0})
    leak(b).exit(10.2, signal=9).final(cg=cg(30 * MIB, oom_kill=1, oom=1, hits=412), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert d.title == TITLES["oom-cgroup"]
    assert "memory limit of 256.0 MiB" in d.summary
    assert "memory.events oom_kill rose from 0 to 1" in text_of(d)
    assert "in the reading taken right after the end" in text_of(d)
    assert "memory.events oom rose from 0 to 1" in text_of(d)
    assert "memory.max is 256.0 MiB" in text_of(d)
    assert "killed by SIGKILL after 10.2 s (exit status 137)" in d.headline
    assert d.facts["limit"] == LIMIT and d.facts["signal"] == "SIGKILL"
    assert not any(KILL_UNSEEN in item for item in d.unseen)  # the kernel sent it


def test_cgroup_oom_counter_seen_in_a_sample_before_the_exit():
    # A large process takes a moment to die: the counter can rise in a sample before the reap.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b, until=9.5)
    b.sample(10.0, mem=250 * MIB, cg=cg(LIMIT, oom_kill=1, oom=1), host=ROOMY)
    b.exit(10.4, signal=9).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert "0.40 s before the end" in text_of(d)


def test_oom_evidence_quotes_the_state_before_the_kill_not_the_dying_process():
    # Shaped like a recorded container run: the counter rises in a live sample, and the
    # samples after it catch the victim while the kernel is taking its memory back.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b, until=9.5)
    full = cg(LIMIT, hits=150, anon=250 * MIB, file=0, shmem=0, kernel=1 * MIB)
    b.sample(9.8, mem=249 * MIB, cg=full, host=ROOMY)
    b.sample(10.0, mem=249 * MIB, cg=cg(LIMIT, oom_kill=1, oom=7, hits=158), host=ROOMY)
    dying = cg(136 * MIB, oom_kill=1, oom=7, hits=158, anon=98 * MIB, file=0)
    b.sample(10.1, mem=0, cg=dying, host=ROOMY)
    b.exit(10.2, signal=9).final(cg=cg(2 * MIB, oom_kill=1, oom=7, hits=158), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    text = text_of(d)
    assert (
        "memory.current was 256.0 MiB (100%) 0.40 s before the end, in the last sample "
        "before the kill" in text
    )
    assert "in that sample the cgroup held 250.0 MiB anonymous memory" in text
    assert "process tree RSS was 249.0 MiB 0.40 s before the end, in the last sample" in text
    assert "136" not in text and "0 B" not in text


def test_host_oom_is_judged_before_the_victim_freed_its_memory():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, until=9.0, usage=6 * GIB, limit=None)
    b.sample(9.5, mem=13 * GIB, cg=cg(13 * GIB, None), host=host(60 * MIB))
    b.sample(9.6, mem=13 * GIB, cg=cg(13 * GIB, None, oom_kill=1), host=host(90 * MIB))
    b.sample(9.7, mem=2 * GIB, cg=cg(2 * GIB, None, oom_kill=1), host=host(11 * GIB))
    b.exit(9.9, signal=9).final(cg=cg(30 * MIB, None, oom_kill=1), host=host(13 * GIB))
    d = classify(b.build())
    assert d.cause == "oom-host"
    assert "host MemAvailable was 60.0 MiB of 16.0 GiB (0%) 0.40 s before the end" in text_of(d)


def test_cgroup_oom_v1_uses_the_v1_file_names():
    b = RecordBuilder(cgroup=CG1).baseline(cg=cg_v1(20 * MIB), host=ROOMY)
    leak(b, make=cg_v1)
    b.exit(10.2, signal=9).final(cg=cg_v1(30 * MIB, oom_kill=1, failcnt=88), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert "memory.oom_control oom_kill rose from 0 to 1" in text_of(d)
    assert "memory.failcnt rose from 0 to 88" in text_of(d)
    assert "memory.limit_in_bytes is 256.0 MiB" in text_of(d)


def test_cgroup_oom_counted_in_a_shared_parent_is_less_certain():
    shared = dict(CG2, own=False)
    b = RecordBuilder(cgroup=shared).baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b).exit(10.2, signal=9).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "nearest parent cgroup" in text_of(d)


def below_a_parent(before, after, alone=True, limit=None, own_oom=0, since=None):
    """The command is OOM-killed at 10 s, in a cgroup below another one that has a limit. The
    count of its limit hits goes from `before` to `after`: at the end, or `since` this time.
    `alone` is False on a kernel without memory.events.local."""
    pod = {"dir": "/sys/fs/cgroup/pod", "max": 512 * MIB, "alone": int(alone)}
    static = {"parents": [pod]}
    b = RecordBuilder().baseline(cg=cg(20 * MIB, limit), host=ROOMY, static=static, above=[before])
    steady(b, usage=400 * MIB, limit=limit, until=60.0)
    for row in b.samples:
        risen = since is not None and row["t"] >= b.START + since
        row["above"] = [after if risen else before]
    b.exit(60.2, signal=9)
    risen = cg(30 * MIB, limit, oom_kill=1, oom=own_oom)
    return b.final(cg=risen, host=ROOMY, static=static, above=[after])


def test_cgroup_oom_from_a_limit_on_a_visible_parent():
    d = classify(below_a_parent(0, 1).build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert (
        "because the parent cgroup /sys/fs/cgroup/pod reached its memory limit of 512.0 MiB"
        in d.summary
    )
    assert "the limit that was hit is on the parent cgroup /sys/fs/cgroup/pod" in text_of(d)
    assert "this cgroup has no memory limit" in text_of(d)
    assert d.facts["limit"] == 512 * MIB


def test_a_limit_of_a_parent_that_was_hit_long_before_is_not_the_reason():
    # Another job below the same parent, say, ran into it 50 s before this kill.
    d = classify(below_a_parent(0, 1, since=10.0).build())
    assert d.cause == "oom-unattributed" and "parent cgroup /sys" not in text_of(d)
    assert classify(below_a_parent(0, 1, since=59.0).build()).cause == "oom-cgroup"


def test_a_parent_counts_the_kills_below_it_as_well():
    # memory.events of a parent also counts what happens in its children, this cgroup too.
    # The own limit was hit here, and the parent's never was.
    for after, alone in ((0, True), (1, False)):  # Linux before 5.2 has no count of its own
        d = classify(below_a_parent(0, after, alone, limit=256 * MIB, own_oom=1).build())
        assert d.cause == "oom-cgroup" and d.confidence == "high"
        assert "parent" not in text_of(d)
        assert "the cgroup reached its memory limit of 256.0 MiB" in d.summary
    # Another cgroup below the parent hit its own limit as the machine ran out of memory.
    b = below_a_parent(3, 3)
    b.samples[-1]["host"] = host(40 * MIB)
    d = classify(b.build())
    assert d.cause == "oom-host" and "parent" not in text_of(d)


def test_an_old_kernel_does_not_say_whose_limit_below_the_parent_it_was():
    d = classify(below_a_parent(0, 1, alone=False).build())
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert (
        "memory.events oom rose on the parent cgroup /sys/fs/cgroup/pod (memory.max 512.0 MiB) "
        "and not on this one: its limit was hit, or that of another cgroup below it"
    ) in text_of(d)


def test_both_the_own_limit_and_a_parents_were_hit():
    d = classify(below_a_parent(0, 1, limit=256 * MIB, own_oom=1).build())
    assert d.cause == "oom-cgroup"
    assert "the cgroup reached its memory limit of 256.0 MiB" in d.summary
    assert "the parent cgroup /sys/fs/cgroup/pod reached its own limit as well" in text_of(d)


def test_an_earlier_oom_kill_at_the_own_limit_does_not_explain_a_later_one():
    # A worker hit the cgroup's limit after 5 s. The machine ran out of memory after 60 s.
    def reading(kills, ooms):
        return cg(60 * MIB, oom_kill=kills, oom=ooms)

    b = RecordBuilder().baseline(cg=reading(0, 0), host=host(6 * GIB, oom_kill=0))
    for i in range(1, 121):
        t, low = i * 0.5, host(6 * GIB if i < 118 else 40 * MIB, oom_kill=int(i >= 10))
        b.sample(t, mem=50 * MIB, child=50 * MIB, cg=reading(int(i >= 10), int(i >= 10)), host=low)
    b.exit(60.2, signal=9).final(cg=reading(2, 1), host=host(4 * GIB, oom_kill=2))
    d = classify(b.build())
    assert d.cause == "oom-host" and "whole machine ran out of memory" in d.summary


def test_host_oom_kill_counted_in_the_cgroup():
    # The cgroup's kill counter rose, but its own limit was never reached: `oom` stayed.
    low = host(40 * MIB, oom_kill=0)
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, until=9.5, usage=6 * GIB, limit=None)
    b.sample(10.0, mem=7 * GIB, cg=cg(7 * GIB, None), host=low)
    b.exit(10.3, signal=9)
    b.final(cg=cg(30 * MIB, None, oom_kill=1), host=host(7 * GIB, oom_kill=1))
    d = classify(b.build())
    assert d.cause == "oom-host" and d.confidence == "medium"
    assert "whole machine ran out of memory" in d.summary
    assert "host MemAvailable was 40.0 MiB of 16.0 GiB" in text_of(d)
    assert "/proc/vmstat oom_kill rose from 0 to 1" in text_of(d)


def test_host_oom_is_not_blamed_on_a_cgroup_that_was_full_of_page_cache():
    # Usage sat at the limit all along (page cache does that), but `oom` never rose.
    low = host(30 * MIB)
    b = RecordBuilder().baseline(cg=cg(LIMIT), host=ROOMY)
    steady(b, until=9.5, usage=LIMIT, hits=900)
    b.sample(10.0, mem=40 * MIB, cg=cg(LIMIT, hits=950), host=low)
    b.exit(10.3, signal=9).final(cg=cg(30 * MIB, oom_kill=1, hits=960), host=low)
    d = classify(b.build())
    assert d.cause == "oom-host"


def test_host_oom_named_by_the_kernel_log():
    b = RecordBuilder(kernel_log="readable").baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, usage=6 * GIB, limit=None)
    b.kmsg(10.25, "Out of memory: Killed process 100 (python) total-vm:9kB, anon-rss:8kB")
    b.exit(10.3, signal=9).final(cg=cg(30 * MIB, None, oom_kill=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-host" and d.confidence == "high"
    assert "the kernel log names pid 100 (python), the command itself" in text_of(d)
    assert not any("kernel log" in item for item in d.unseen)


def test_cgroup_oom_named_by_the_kernel_log_without_any_counter():
    b = RecordBuilder(cgroup=None, kernel_log="readable").baseline(host=ROOMY)
    steady(b, cgroup=False)
    b.kmsg(10.25, "Memory cgroup out of memory: Killed process 100 (python) total-vm:9kB")
    b.exit(10.3, signal=9).final(host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup"


def test_the_kernel_log_has_other_process_ids_than_a_container():
    # There, 100 is the job, and in the log it is some process of the machine.
    for pid_ns, same in (("pid:[4026531836]", True), ("pid:[4026532573]", False)):
        b = RecordBuilder(kernel_log="readable", pid_ns=pid_ns)
        b.baseline(cg=cg(20 * MIB), host=ROOMY)
        steady(b)
        b.kmsg(10.25, "Out of memory: Killed process 100 (cron) total-vm:9kB, anon-rss:8kB")
        b.exit(10.3, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
        d = classify(b.build())
        assert d.cause == ("oom-host" if same else "sigkill")
        assert ("cron" in text_of(d)) is same
        told = "the kernel log: it names processes by their ids on the host"
        assert any(item.startswith(told) for item in d.unseen) is not same


def with_a_worker(end=60.0, killed_at=20.0, **meta):
    """A job with a worker, pid 555, that the kernel kills for memory at that time. The kernel
    log can be read. The job runs on until `end`."""
    b = RecordBuilder(kernel_log="readable", **meta).baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, int(end / 0.5) + 1):
        t, kills = i * 0.5, int(i * 0.5 >= killed_at)
        top = [[100, 60 * MIB, "python"], *([] if kills else [[555, 20 * MIB, "python"]])]
        counts = {"cg": cg(80 * MIB, oom_kill=kills, oom=kills), "host": host(8 * GIB)}
        counts["host"]["oom_kill"] = kills
        b.sample(t, mem=80 * MIB, child=60 * MIB, top=top, **counts)
        if t == killed_at:
            b.kmsg(
                t + 0.01, "Memory cgroup out of memory: Killed process 555 (python) total-vm:9kB"
            )
    return b


def ended(b, t, **exit):
    kills = {"cg": cg(20 * MIB, oom_kill=1, oom=1), "host": host(8 * GIB, oom_kill=1)}
    return classify(b.exit(t, **exit).final(**kills).build())


def test_the_kernel_log_shows_that_the_command_outlived_an_oom_kill():
    # The command goes 0.3 s after a worker was OOM-killed: as fast as if it had been that one.
    b = with_a_worker(end=20.0)
    d = ended(b, 20.3, signal=9)
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "The command went on: the kernel log names pid 555 (python)" in text_of(d)
    # A line is missing: it is not known then whom the second kill hit.
    b = with_a_worker(end=20.0)
    b.samples[-1]["host"]["oom_kill"] = 2
    b.exit(20.3, signal=9).final(cg=cg(MIB, oom_kill=2, oom=2), host=host(8 * GIB, oom_kill=2))
    assert classify(b.build()).cause == "oom-cgroup"


def test_exit_code_137_long_after_a_worker_was_oom_killed_is_another_kill():
    sh = {"argv": ("sh", "train.sh")}
    d = ended(with_a_worker(end=60.0, **sh), 60.2, code=137)
    assert d.cause == "sigkill" and "names pid 555" not in d.summary
    for end, confidence in ((20.0, "high"), (29.0, "medium")):
        d = ended(with_a_worker(end=end, **sh), end + 0.2, code=137)
        assert d.cause == "oom-cgroup" and d.confidence == confidence
        assert "the kernel log names pid 555 (python), a process of this job" in text_of(d)
    # The process that the shell waited for ran on after the worker's end. That fits another
    # kill, and so does a stop request in between.
    b = with_a_worker(end=29.0, **sh)
    b.py[200] = stack_samples(200, [1.0, 20.0, 29.1], ppid=100)
    assert ended(b, 29.2, code=137).cause == "sigkill"
    b = with_a_worker(end=29.0, **sh).signal(25.0, "SIGTERM")
    assert ended(b, 29.2, code=137).cause == "term-then-kill"


def test_processes_whose_stacks_were_not_read_are_of_the_job_too():
    # The kernel log names one that no sample shows, because it held little memory.
    b = RecordBuilder(kernel_log="readable", cgroup=None, argv=("sh", "train.sh"))
    b.baseline(host=ROOMY)
    steady(b, cgroup=False)
    b.kmsg(10.25, "Out of memory: Killed process 777 (python) total-vm:9kB, anon-rss:8kB")
    b.exit(10.3, code=137).final(host=ROOMY)
    b.py[200] = stack_samples(200, [1.0, 10.0], ppid=100)
    rec = b.build()
    assert classify(rec).cause == "sigkill"
    rec.unread = {777}
    d = classify(rec)
    assert d.cause == "oom-host"
    assert "the kernel log names pid 777 (python), a process of this job" in text_of(d)


def test_a_process_whose_parent_s_stacks_were_not_read_is_not_what_the_command_waited_for():
    b = with_a_worker(end=29.0, argv=("sh", "train.sh"))
    b.py[300] = stack_samples(300, [1.0, 20.0, 29.1], ppid=200)
    causes = []
    for unread in (set(), {200}):
        b.events = b.events[: -3 if causes else None]
        ended(b, 29.2, code=137)
        rec = b.build()
        rec.unread = unread
        causes.append(classify(rec).cause)
    assert causes == ["sigkill", "oom-cgroup"]


def test_the_id_of_a_process_that_had_left_can_be_another_one_s():
    b = with_a_worker(end=20.0, argv=("sh", "train.sh"))
    b.py[555] = stack_samples(555, [1.0, 3.0], exit_t=4.0)  # and the OOM kill came at 20 s
    d = ended(b, 20.2, code=137)
    assert "a process of this job" not in text_of(d)
    assert "kernel log, about a process that the record does not know: " in text_of(d)


def test_without_a_cgroup_the_kernel_log_tells_whose_the_machine_s_kills_were():
    # The browser was killed for memory, and 10 s later somebody killed the job.
    for pid, cause in ((31337, "sigkill"), (100, "oom-host")):
        b = RecordBuilder(cgroup=None, kernel_log="readable").baseline(host=ROOMY)
        steady(b, cgroup=False)
        b.kmsg(10.25, f"Out of memory: Killed process {pid} (chrome) total-vm:9kB")
        b.exit(10.3, signal=9).final(host=host(8 * GIB, oom_kill=1))
        d = classify(b.build())
        assert d.cause == cause and d.confidence == "high", d
        assert ("The kernel log names pid 31337 (chrome)" in text_of(d)) is (pid == 31337)


def test_without_a_cgroup_an_older_kill_on_the_machine_is_not_the_end():
    b = RecordBuilder(cgroup=None).baseline(host=ROOMY)
    steady(b, until=60.0, cgroup=False)
    for row in b.samples[40:]:
        row["host"] = host(8 * GIB, oom_kill=1)
    d = classify(b.exit(60.2, signal=9).final(host=host(8 * GIB, oom_kill=1)).build())
    assert d.cause == "sigkill" and d.confidence == "high"
    assert "rose by 1 on the host during the run, the last time 39.7 s before" in text_of(d)


def test_kernel_log_line_about_another_process_is_ignored():
    b = RecordBuilder(kernel_log="readable").baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b.kmsg(10.25, "Out of memory: Killed process 31337 (chrome) total-vm:9kB")
    b.exit(10.3, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill"
    assert "31337" not in text_of(d)


def test_oom_kill_with_no_limit_in_sight():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, usage=300 * MIB, limit=None)
    b.exit(10.3, signal=9).final(cg=cg(30 * MIB, None, oom_kill=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-unattributed" and d.confidence == "medium"
    assert "parent cgroup that is not visible" in d.summary
    assert any("cgroups above the visible ones" in item for item in d.unseen)


BARE = {**CG2, "path": "/user.slice/job", "dir": "/sys/fs/cgroup/user.slice/job", "whole": True}


def killed_on_a_bare_host(left, before=(0,), after=(0,), cgroup=BARE, **last):
    """An OOM kill with `left` bytes of the machine's memory free at the last sample. There is
    one cgroup above that of the job: `before` and `after` count its limit hits."""
    above = {"dir": "/sys/fs/cgroup/user.slice", "max": None, "alone": 1}
    static = {"oom_group": 0, "parents": [above]}
    b = RecordBuilder(cgroup=cgroup)
    b.baseline(cg=cg(20 * MIB, None), host=ROOMY, static=static, above=before)
    steady(b, until=9.5, limit=None)
    b.sample(10.0, mem=2 * GIB, cg=cg(2 * GIB, None), host=host(left))
    b.exit(10.3, signal=9)
    risen = cg(30 * MIB, None, oom_kill=1, **last)
    b.final(cg=risen, host=ROOMY, static=static, above=after)
    return classify(b.build())


def test_an_oom_kill_with_every_limit_in_sight_and_none_reached_was_the_machine_s():
    d = killed_on_a_bare_host(left=5 * GIB)
    assert d.cause == "oom-host" and d.confidence == "medium"
    assert "neither on this job's cgroup nor on one above it" in d.summary
    assert "The samples do not show the shortage" in d.summary
    assert "host MemAvailable was 5.0 GiB" in text_of(d)
    d = killed_on_a_bare_host(left=50 * MIB)
    assert d.cause == "oom-host" and d.confidence == "high"
    assert "do not show the shortage" not in d.summary


@pytest.mark.parametrize(
    "why, change",
    [
        ("in a container the cgroups above it do not show", {"cgroup": CG2}),
        ("the limit above was reached", {"after": (1,)}),
        ("whether it was is not known", {"after": (None,)}),
        ("nor is it here", {"before": None}),
    ],
)
def test_an_oom_kill_is_not_the_machine_s_when_a_limit_may_have_been_reached(why, change):
    d = killed_on_a_bare_host(left=5 * GIB, **change)
    assert d.cause == "oom-unattributed" and d.confidence == "medium", why
    assert "The machine can also have run out of memory after the last sample" in d.summary


def test_a_limit_of_the_job_s_own_cgroup_on_a_bare_host_is_named():
    d = killed_on_a_bare_host(left=5 * GIB, oom=1)
    assert d.cause == "oom-cgroup" and d.confidence == "high"


def test_oom_seen_only_in_the_machine_wide_counter():
    b = RecordBuilder(cgroup=None).baseline(host=ROOMY)
    steady(b, until=9.5, cgroup=False)
    b.sample(10.0, mem=6 * GIB, host=host(50 * MIB))
    b.exit(10.3, signal=9).final(host=host(7 * GIB, oom_kill=1))
    d = classify(b.build())
    assert d.cause == "oom-host" and d.confidence == "medium"
    assert "/proc/vmstat oom_kill rose from 0 to 1" in text_of(d)
    assert "nothing ties that kill to this job by name" in text_of(d)
    assert any("no cgroup with memory files" in item for item in d.unseen)
    b.samples.pop()  # there was room at the last sample
    d = classify(b.build())
    assert d.cause == "oom-unattributed" and d.confidence == "medium"
    assert "No cgroup with memory files was found, so a limit would not show here" in d.summary


SCOPE = "/system.slice/run-r1.scope"


def in_a_scope(where="exit", dying=True, line=None, last=ROOMY, **meta):
    """`whykilled run -- systemd-run --scope -p MemoryMax=... job`: the kernel kills the command
    for memory at 10 s, in a cgroup that is not whykilled's. The record has the path of that
    cgroup from the exit or from the samples."""
    b = RecordBuilder(kernel_log="readable" if line else "Permission denied", **meta)
    b.baseline(cg=cg(20 * MIB, 512 * MIB), host=host(8 * GIB))
    steady(b, until=9.0, limit=512 * MIB, host_reading=host(8 * GIB))
    b.sample(9.5, mem=90 * MIB, cg=cg(21 * MIB, 512 * MIB), host=last)
    risen = {**last, "oom_kill": 1}
    b.sample(10.0, mem=90 * MIB, cg=cg(21 * MIB, 512 * MIB), host=risen, dying=dying)
    if where == "samples":
        for row in b.samples:
            row["apart"] = SCOPE
    if line:
        b.kmsg(10.01, line)
    b.exit(10.2, signal=9, **({"apart": SCOPE} if where == "exit" else {}))
    return b.final(cg=cg(20 * MIB, 512 * MIB), host=risen)


@pytest.mark.parametrize("dying", [True, None])  # None: it was gone before that was read
@pytest.mark.parametrize("where", ["exit", "samples"])
def test_an_oom_kill_of_a_command_in_a_cgroup_of_its_own(where, dying):
    d = classify(in_a_scope(where, dying=dying).build())
    assert d.cause == "oom-unattributed" and d.confidence == "medium"
    other = f"ran in another cgroup ({SCOPE}) than the one that whykilled was started in"
    assert other in d.summary and "is the usual reason" in d.summary
    assert "so the memory limit there is not in the record" in d.summary
    assert "/proc/vmstat oom_kill rose from 0 to 1" in text_of(d)
    assert ("the command had been sent SIGKILL by then" in text_of(d)) is bool(dying)
    assert "512.0 MiB" not in text_of(d)  # the limit of whykilled's cgroup is no part of this
    assert f"{other}, which did not count that kill" in text_of(d)
    assert any(f"limit of {SCOPE}, the cgroup that the command" in item for item in d.unseen)
    assert "systemd-run --scope -p MemoryMax=2G whykilled run" in d.checks[0]


def beside_a_foreign_kill(where="samples", stopped=False, ended=True):
    """The command is killed with SIGKILL at 10 s and needs a while to be gone. The kernel kills
    a process of another cgroup then. The record says so in a sample, at the exit or nowhere."""
    within = {"within": True}
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    if stopped:
        b.signal(7.0, "SIGTERM")
    risen = {**ROOMY, "oom_kill": 1}
    more = within if where == "samples" else {}
    b.sample(10.5, mem=60 * MIB, cg=cg(80 * MIB), host=risen, dying=True, **more)
    b.sample(11.0, mem=60 * MIB, cg=cg(80 * MIB), host=risen)
    if ended:
        b.exit(11.4, signal=9, **(within if where == "exit" else {}))
        b.final(cg=cg(20 * MIB), host=risen)
    return classify(b.build())


@pytest.mark.parametrize("where", ["samples", "exit"])
def test_an_oom_kill_elsewhere_while_the_command_was_dying_is_not_the_cause(where):
    d = beside_a_foreign_kill(where)
    assert d.cause == "sigkill" and d.confidence == "high"
    assert "shows no out-of-memory kill of this job, no sign of memory running out" in d.summary
    assert "The kernel killed another process then, outside of this cgroup" in text_of(d)
    d = beside_a_foreign_kill(where, stopped=True)
    assert d.cause == "term-then-kill" and d.confidence == "high"
    d = beside_a_foreign_kill(ended=False)  # and whykilled was killed as well
    assert d.cause == "vanished"


def test_an_oom_kill_elsewhere_while_a_command_in_an_unknown_cgroup_was_dying():
    # cgroup v1 does not tell in which cgroup a process was that has ended.
    for stopped, cause in ((False, "sigkill"), (True, "term-then-kill")):
        d = beside_a_foreign_kill(where=None, stopped=stopped)
        assert d.cause == cause and d.confidence == "medium"
        assert "If it had left whykilled's cgroup by then, that kill may have been" in text_of(d)


def test_an_oom_kill_in_a_cgroup_of_its_own_with_more_to_go_by():
    line = "Memory cgroup out of memory: Killed process 100 (python) total-vm:9kB"
    d = classify(in_a_scope(line=line).build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert f"because its own cgroup ({SCOPE}) reached its memory limit." in d.summary
    assert any("systemd-run --scope" in item for item in d.checks)
    d = classify(in_a_scope(last=host(40 * MIB)).build())
    assert d.cause == "oom-host" and "a limit there would not show here" in d.summary
    assert f"The command ran in another cgroup ({SCOPE}) than the one that" in d.summary
    # Another process of the machine was killed, and the command was not.
    line = "Out of memory: Killed process 31337 (chrome) total-vm:9kB"
    assert classify(in_a_scope(dying=False, line=line).build()).cause == "sigkill"


def test_a_command_in_a_cgroup_of_its_own_that_a_process_killed():
    b = in_a_scope(dying=None)
    for row in [*b.samples, *b.events]:
        if "host" in row:
            row["host"] = host(8 * GIB)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "high"
    assert "killed nothing on this host during the run" in text_of(d)
    assert f"the memory and the limit of {SCOPE}, the cgroup that the command" in d.unseen[1]


def test_wrapper_reports_137_after_an_oom_kill_of_its_child():
    b = RecordBuilder(argv=("sh", "-c", "python train.py")).baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b).exit(10.4, code=137).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert "exit code 137 is 128 + 9" in text_of(d)
    assert "killed a process of the job" in d.summary
    assert "exited with code 137" in d.headline


def test_exit_code_1_after_a_worker_was_oom_killed():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b, until=8.0)
    b.sample(8.5, mem=120 * MIB, cg=cg(130 * MIB, oom_kill=1, oom=1), host=ROOMY)
    b.out(8.6, "RuntimeError: DataLoader worker (pid 4321) is killed by signal: Killed.")
    b.exit(9.0, code=1).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup"
    assert "a process of the job other than the command itself" in d.summary
    assert "it exited with code 1, 0.50 s after the OOM-kill counter rose" in text_of(d)
    assert "DataLoader worker process died" in text_of(d)


def test_exit_0_mentions_an_oom_kill_that_happened_on_the_way():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b.exit(10.0, code=0).final(cg=cg(30 * MIB, oom_kill=2, oom=2), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "ok"
    assert "memory.events oom_kill rose by 2 during the run" in text_of(d)


# --------------------------------------------------- whom an OOM kill in the cgroup hit


def stack_samples(pid, times, exit_t=None, ppid=None):
    return PyRecord(
        pid=pid,
        ppid=ppid,
        started=RecordBuilder.START + 0.05,
        interval=0.1,
        samples=[
            StackSample(RecordBuilder.START + t, {1: [Frame("job.py", 1, "f")]}) for t in times
        ],
        exit_t=None if exit_t is None else RecordBuilder.START + exit_t,
    )


def killed_after_an_oom_kill(
    gap, after=None, argv=("python", "train.py"), code=None, took=None, dying=None
):
    """A process of the cgroup is OOM-killed at 20 s, and the command ends `gap` seconds
    later. `after` is what the command itself holds then: None is a command that is gone.
    `dying`: had the command been sent SIGKILL when the counter was read?"""
    b = RecordBuilder(argv=argv).baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, int((20.0 + gap) / 0.5) + 1):
        t = i * 0.5
        risen = {"oom_kill": 1, "oom": 1, "hits": 3} if t >= 20.0 else {}
        more = {"child": 60 * MIB} if t < 20.0 else {"child": after} if after is not None else {}
        if t == 20.0:
            more.update({k: v for k, v in (("took", took), ("dying", dying)) if v is not None})
        b.sample(t, mem=200 * MIB, cg=cg(210 * MIB, **risen), host=ROOMY, **more)
    b.exit(20.0 + gap, signal=9 if code is None else None, code=code)
    return b.final(cg=cg(30 * MIB, oom_kill=1, oom=1, hits=3), host=ROOMY)


@pytest.mark.parametrize("gap", [0.6, 4.0, 20.0])
def test_a_command_whose_stack_was_sampled_after_the_oom_kill_was_not_its_victim(gap):
    b = killed_after_an_oom_kill(gap, after=None)
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 19.9, 20.0 + gap - 0.1])
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "the last sample shows no memory running out" in d.summary
    assert d.title == "SIGKILL sent by a process"  # the cgroup had run out of memory before
    assert (
        f"The OOM killer had killed another process of the cgroup {fmt_secs(gap)} before, and "
        "the job ran on" in d.summary
    )
    later = fmt_secs(gap - 0.1)
    assert f"The command went on: its stack was sampled {later} later" in text_of(d)
    # A stack from before the kill shows nothing, and then the OOM killer is the likely one.
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 19.9])
    assert classify(b.build()).cause == "oom-cgroup"


def test_a_command_that_still_held_its_memory_after_the_oom_kill_was_not_its_victim():
    d = classify(killed_after_an_oom_kill(4.0, after=45 * MIB).build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "The command went on: it held 45.0 MiB of memory 4.00 s later" in text_of(d)
    # Half a second is not enough for that: a process that is killed takes a moment to go.
    assert classify(killed_after_an_oom_kill(0.6, after=60 * MIB).build()).cause == "oom-cgroup"


@pytest.mark.parametrize("after", [None, 0])
def test_a_victim_that_takes_long_to_be_gone(after):
    # As with a driver that gives a GPU back: the memory is gone, the process is not yet.
    d = classify(killed_after_an_oom_kill(14.0, after=after).build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert "the rise showed 14.0 s before the end" in text_of(d)


def test_without_any_sign_of_the_command_the_time_decides_whom_the_oom_kill_hit():
    for gap, cause in ((1.5, "oom-cgroup"), (4.0, "sigkill")):
        b = killed_after_an_oom_kill(gap)
        for sample in b.samples:
            sample.pop("child", None)
        assert classify(b.build()).cause == cause


@pytest.mark.parametrize("took, gap", [(0.1, 0.3), (2.05, 2.15), (3.73, 5.6), (40.0, 40.1)])
def test_an_oom_kill_came_as_late_as_the_sample_that_shows_it_was_complete(took, gap):
    # A machine that is short of memory can take seconds over one sample. The size of the
    # command is read first, the kill comes while the rest is read, and the counter is last.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, 40):
        size = i * 5 * MIB
        b.sample(i * 0.5, mem=size, child=size, cg=cg(size + 10 * MIB), host=ROOMY)
    risen = cg(14 * MIB, oom_kill=1, oom=1, hits=3)
    b.sample(20.0, mem=200 * MIB, child=200 * MIB, took=took, cg=risen, host=ROOMY)
    d = classify(b.exit(20.0 + gap, signal=9).final(cg=risen, host=ROOMY).build())
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert f"the rise showed {fmt_secs(gap - took)} before the end" in text_of(d)


def test_the_kernel_says_whether_the_oom_kill_hit_the_command():
    # However late the end is seen: the victim can take long to be gone, or whykilled to look.
    for gap in (0.1, 5.0, 45.0):
        d = classify(killed_after_an_oom_kill(gap, after=60 * MIB, dying=True).build())
        assert d.cause == "oom-cgroup" and d.confidence == "high", gap
        assert "the command had been sent SIGKILL by then" in text_of(d)
    # And however soon it is: this one was killed by something else, just after a worker was.
    d = classify(killed_after_an_oom_kill(0.1, dying=False).build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "killed another process of the cgroup 0.10 s before, and the job ran on" in d.summary
    assert "The command went on: it had not been sent SIGKILL when that was read" in text_of(d)


def test_a_stop_request_that_reached_a_command_which_was_dying_did_not_end_it():
    b = killed_after_an_oom_kill(8.0, after=60 * MIB, dying=True).signal(23.0, "SIGTERM")
    assert classify(b.build()).cause == "oom-cgroup"
    b = killed_after_an_oom_kill(8.0, after=60 * MIB, dying=False).signal(23.0, "SIGTERM")
    assert classify(b.build()).cause == "term-then-kill"
    # Not known, and the request came while the sample was taken: before or after the kill.
    b = killed_after_an_oom_kill(3.5, took=3.0).signal(21.0, "SIGTERM")
    assert classify(b.build()).cause == "oom-cgroup"


def test_only_a_command_that_was_seen_after_the_oom_kill_is_said_to_have_gone_on():
    b = killed_after_an_oom_kill(4.0)
    for sample in b.samples:
        sample.pop("child", None)
    d = classify(b.build())  # by the time alone, as nothing else is recorded
    assert d.cause == "sigkill" and d.confidence == "low"
    assert "the job ran on" not in d.summary and "another process" not in d.summary
    assert "The OOM killer had killed a process of the cgroup 4.00 s before." in d.summary
    assert d.title == "SIGKILL sent by a process"  # memory had run out, so no word on pressure


def test_a_stack_from_while_a_slow_sample_was_taken_does_not_show_a_survivor():
    b = killed_after_an_oom_kill(1.0, took=0.5)
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 20.4])
    assert classify(b.build()).cause == "oom-cgroup"


def test_a_launcher_reports_137_and_the_stacks_show_who_was_killed():
    def launched(gap, **last):
        b = killed_after_an_oom_kill(gap, after=2 * MIB, argv=("sh", "run.sh"), code=137)
        for name, (pid, ppid, t) in last.items():
            b.py[pid] = stack_samples(pid, [1.0, t], ppid=ppid)
            b.py[pid].argv = ["python", f"{name}.py"]
        return classify(b.build())

    train, server, worker = (200, 100, 19.9), (300, 100, 23.0), (201, 200, 19.9)
    killed_at_once = launched(0.2, train=train)
    assert killed_at_once.cause == "oom-cgroup" and killed_at_once.confidence == "high"
    assert launched(3.0, train=train).confidence == "high"  # the script cleaned up first
    late = launched(9.0, train=train)
    assert late.cause == "oom-cgroup" and late.confidence == "medium"
    # A service that the script had started beside it goes on.
    assert launched(3.0, train=train, server=server).cause == "oom-cgroup"
    # A worker of the program was the victim, and the program went on.
    d = launched(3.0, train=(200, 100, 22.9), worker=worker)
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "killed another process of the cgroup 3.00 s before, and the job ran on" in d.summary
    assert launched(3.0, train=(200, 100, 22.9)).cause == "sigkill"  # a worker of another kind


# --------------------------------------------- an error exit, and what it is blamed on

WORKER_LOST = "concurrent.futures.process.BrokenProcessPool: A process in the process pool was ..."


def job_with_an_oom_kill(kill_at, exit_at, last_line, **exit_fields):
    """A process of the cgroup is OOM-killed at `kill_at`; the command exits at `exit_at`."""
    killed = {"oom_kill": 1, "oom": 1, "hits": 3}
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    step = exit_at / 200
    for i in range(200):
        more = killed if i * step >= kill_at else {}
        b.sample(i * step, mem=100 * MIB, cg=cg(120 * MIB, **more), host=ROOMY)
    b.out(exit_at - 0.1, last_line, stream="e")
    return b.exit(exit_at, **exit_fields).final(cg=cg(30 * MIB, **killed), host=ROOMY)


@pytest.mark.parametrize("kill_at, exit_at", [(60.0, 18_000.0), (100.0, 600.0), (60.0, 95.0)])
def test_an_ordinary_error_is_not_blamed_on_an_earlier_oom_kill(kill_at, exit_at):
    # A worker that was replaced hours ago, or somebody else's process in a shared cgroup.
    b = job_with_an_oom_kill(kill_at, exit_at, "ValueError: too many values to unpack", code=1)
    d = classify(b.build())
    assert d.cause == "exit-code" and d.confidence is None
    assert "memory.events oom_kill rose by 1 during the run, the last time" in text_of(d)
    assert "nothing in the record ties that to this exit" in text_of(d)


def test_a_message_about_a_lost_worker_ties_an_older_oom_kill_to_the_exit():
    # The program finds out when it asks the pool for a result, which may be much later.
    d = classify(job_with_an_oom_kill(100.0, 600.0, WORKER_LOST, code=1).build())
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "killed a process of the job other than the command itself" in d.summary


@pytest.mark.parametrize(
    "line",
    [
        "subprocess.CalledProcessError: Command '['x']' died with <Signals.SIGKILL: 9>.",
        "run.sh: line 3:  4321 Killed                  python train.py",
        "make: *** [Makefile:2: all] Error 137",
        "make[1]: *** [Makefile:9: test] Killed",
        "traceback : Signal 9 (SIGKILL) received by PID 4321",
        "RuntimeError: DataLoader worker (pid(s) 4321) exited unexpectedly",
    ],
)
def test_other_messages_about_a_killed_process(line):
    d = classify(job_with_an_oom_kill(100.0, 600.0, line, code=2).build())
    assert d.cause == "oom-cgroup", line


def test_an_oom_kill_just_before_the_exit_is_the_likely_reason_without_a_message():
    d = classify(job_with_an_oom_kill(596.0, 600.0, "giving up", code=1).build())
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "killed a process of this cgroup other than the command itself" in d.summary
    told = classify(job_with_an_oom_kill(596.0, 600.0, WORKER_LOST, code=1).build())
    assert told.confidence == "high"


def test_a_worker_lost_to_a_bus_error_was_not_killed_for_memory():
    line = (
        "RuntimeError: DataLoader worker (pid 4321) is killed by signal: Bus error. It is "
        "possible that dataloader's workers are out of shared memory."
    )
    d = classify(job_with_an_oom_kill(100.0, 600.0, line, code=1).build())
    assert d.cause == "exit-code"
    assert "PyTorch reports that a DataLoader worker process died" in text_of(d)
    assert "the output suspects a lack of shared memory" in text_of(d)


def test_an_enemy_that_was_killed_is_not_a_process():
    for line in ("Enemies: 12 Killed", "Killed the old server", "line 3: 12 Killedeer birds"):
        d = classify(job_with_an_oom_kill(100.0, 600.0, line, code=1).build())
        assert d.cause == "exit-code", line


def test_output_that_could_not_be_written_is_evidence():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b._event(5.0, "lost", stream="o", error="No space left on device")
    b.exit(10.0, code=1)
    b._event(10.1, "lost", stream="o", bytes=3 * MIB, error="No space left on device")
    b.final(cg=cg(30 * MIB), host=ROOMY)
    line = "3.0 MiB of the command's stdout could not be written: No space left on device"
    assert classify(b.build()).evidence.count(line) == 1
    b.events = [ev for ev in b.events if "bytes" not in ev]  # the record stops before the total
    assert (
        "a part of the command's stdout could not be written: No space left on device"
        in text_of(classify(b.build()))
    )


# ------------------------------------------------- crashes that memory does play a part in


def test_an_abort_after_a_failed_allocation_is_not_called_a_bug_in_native_code():
    b = RecordBuilder(argv=("./solver", "big.in")).baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b)
    b.out(9.9, "terminate called after throwing an instance of 'std::bad_alloc'", stream="e")
    b.exit(10.0, signal=6, as_limit=8 * GIB).final(cg=cg(30 * MIB, None), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "crash"
    assert d.title == "a memory allocation failed, and the process ended with SIGABRT"
    assert "The process was refused memory" in d.summary
    assert "at most 8.0 GiB of address space (`ulimit -v`)" in text_of(d)
    assert "ulimit -v" in " ".join(d.checks)


# As Node.js 23.7 prints it. The lines of its native stack come after that.
JS_HEAP = "FATAL ERROR: Reached heap limit Allocation failed - JavaScript heap out of memory"


@pytest.mark.parametrize(
    "line, title",
    [
        ("terminate called after throwing an instance of 'std::bad_alloc'", "a memory allocation"),
        (JS_HEAP, "the JavaScript heap was full"),
    ],
)
def test_a_core_dump_puts_time_between_the_last_words_and_the_end(line, title):
    def crash(took: float, core=True, later: float | None = None, stack: float | None = None):
        b = RecordBuilder().baseline(host=ROOMY)
        b.sample(299.4, mem=10 * GIB, host=ROOMY).sample(299.9, mem=MIB, host=ROOMY)
        b.out(300.0 - took, line, stream="e")
        if later is not None:
            b.out(300.0 - later, "epoch 7", stream="o")
        if stack is not None:
            b.py[100] = PyRecord(pid=100, started=b.START, interval=0.1)
            b.py[100].samples = [StackSample(b.START + 300.0 - stack, {})]
        b.exit(300.0, signal=6, core=core)
        return classify(b.final(host=ROOMY).build()).title

    native = "crash in native code (SIGABRT)"
    assert crash(29.0, core=False).startswith(title) and crash(31.0, core=False) == native
    # The kernel took 17 s for 4 GiB. The process ends only after that.
    assert crash(45.0).startswith(title) and crash(200.0).startswith(title)
    assert crash(299.0) == native
    # It went on after those words, so something else ended it.
    assert crash(45.0, later=5.0) == native and crash(45.0, stack=5.0) == native
    assert crash(45.0, later=44.0, stack=44.9).startswith(title)


@pytest.mark.parametrize("end", [{"signal": 6}, {"code": 134}])
def test_a_full_javascript_heap_is_not_called_a_bug_in_native_code(end):
    b = RecordBuilder(argv=("node", "build.js")).baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b).out(9.8, JS_HEAP, stream="e")
    for i in range(39):
        b.out(9.9, f"{i}: 0x10298ef94 node::Frame() [/usr/bin/node]", stream="e")
    b.exit(10.0, **end).final(cg=cg(30 * MIB, None), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "crash" and d.confidence == "high"
    assert d.title == "the JavaScript heap was full, and the process ended with SIGABRT"
    assert "in native code" not in d.summary and "a limit of its own" in d.summary
    assert "--max-old-space-size" in " ".join(d.checks) and "ulimit" not in " ".join(d.checks)


def test_a_memory_error_names_the_limit_on_the_process():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).out(9.9, "MemoryError", stream="e")
    b.exit(10.0, code=1, as_limit=GIB).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "exit-code"
    assert "at most 1.0 GiB of address space" in text_of(d)
    assert "sampler thread" not in text_of(d)  # no Python process that has one is on record
    b.py[100] = PyRecord(pid=100, started=b.START)
    assert "sampler thread" not in text_of(classify(b.build()))  # it takes little with musl
    b.meta["libc"] = "glibc 2.41"
    told = "whykilled's sampler thread takes about {} MiB of that in each Python process"
    assert told.format(66) in text_of(classify(b.build()))
    (ended,) = (ev for ev in b.events if "as_limit" in ev)
    ended["stack_limit"] = 8 * MIB  # `ulimit -s`, which is also the size of a thread's stack
    assert told.format(72) in text_of(classify(b.build()))
    assert "`--stack-interval 0` runs" in text_of(classify(b.build()))
    b.meta["faulthandler"] = True  # a thread turns that on
    assert "`--stack-interval 0 --no-faulthandler` runs" in text_of(classify(b.build()))
    b.meta["stack_interval"] = 0
    assert "sampler thread" not in text_of(classify(b.build()))
    b.meta["stack_interval"] = 0.1
    ended["as_limit"] = 64 * GIB  # that small part of it does not matter then
    text = text_of(classify(b.build()))
    assert "at most 64.0 GiB of address space" in text and "sampler thread" not in text


SHM_LINE = (
    "ERROR: Unexpected bus error encountered in worker. This might be caused by insufficient "
    "shared memory (shm)."
)


@pytest.mark.parametrize(
    "line, used, title, confidence",
    [
        (SHM_LINE, 63.9, "shared memory ran out (SIGBUS)", "high"),
        (SHM_LINE, 10.0, "shared memory ran out (SIGBUS)", "medium"),
        ("step 9", 63.9, "shared memory ran out (SIGBUS)", "medium"),
        ("step 9", 10.0, "crash in native code (SIGBUS)", "high"),
    ],
)
def test_a_bus_error_and_dev_shm(line, used, title, confidence):
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, 21):
        shm = [int(used * MIB), 64 * MIB]
        b.sample(i * 0.5, mem=100 * MIB, cg=cg(120 * MIB), host=ROOMY, shm=shm)
    b.out(10.1, line, stream="e")
    b.exit(10.2, signal=7, name="SIGBUS").final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert (d.cause, d.title, d.confidence) == ("crash", title, confidence)
    assert f"/dev/shm held {used:.1f} MiB of the 64.0 MiB that fit, at the last" in text_of(d)
    assert "--shm-size" in " ".join(d.checks)


@pytest.mark.parametrize("platform, code", [("linux", 135), ("darwin", 138)])
def test_a_script_reports_a_bus_error_of_its_child(platform, code):
    b = RecordBuilder(platform=platform, argv=("sh", "run.sh")).baseline(host=ROOMY)
    d = classify(steady(b).exit(10.0, code=code).final(host=ROOMY).build())
    assert d.cause == "crash" and "SIGBUS" in d.title


# ------------------------------------------------------------------------ CPU time limit


def spent(cpu_limit=1800, wrapped=False, **fields):
    b = RecordBuilder(argv=("sh", "run.sh") if wrapped else ("python", "train.py"))
    b.baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b)
    how = {"code": 137} if wrapped else {"signal": 9}
    b.exit(1900.0, cpu_limit=cpu_limit, **how, **fields).final(cg=cg(30 * MIB, None), host=ROOMY)
    return classify(b.build())


def test_the_kernels_own_sigkill_at_the_hard_cpu_limit():
    d = spent(cpu=1799.98, cpu_all=1800.4)
    assert d.cause == "cpu-limit" and d.confidence == "high"
    assert "the hard CPU time limit (RLIMIT_CPU) was 30 min 0 s per process" in text_of(d)
    assert "the command itself had used 29 min 59 s of CPU time at the end" in text_of(d)
    assert "ulimit -t" in " ".join(d.checks)
    assert not any("who sent the SIGKILL" in item for item in d.unseen)  # the kernel did


def test_a_kill_below_the_cpu_limit_is_not_blamed_on_it():
    assert spent(cpu=900.0, cpu_all=900.0).cause == "sigkill"
    # The children of the command used the time, and each of them has the limit for itself.
    assert spent(cpu=3.0, cpu_all=5400.0).cause == "sigkill"
    assert spent(cpu_limit=None, cpu=5400.0, cpu_all=5400.0).cause == "sigkill"
    for limit, below in ((1, 0.8), (10, 9.5), (1800, 1750.0), (86400, 84000.0)):
        assert spent(cpu_limit=limit, cpu=below, cpu_all=below).cause == "sigkill"
        assert spent(cpu_limit=limit, cpu=limit, cpu_all=limit).cause == "cpu-limit"


def test_a_child_that_may_have_reached_the_cpu_limit():
    d = spent(wrapped=True, cpu=0.01, cpu_all=1800.3)
    assert d.cause == "cpu-limit" and d.confidence == "medium"
    assert "exit code 137 is 128 + 9" in text_of(d)
    assert "the command and the processes it waited for had used 30 min 0 s" in text_of(d)
    assert spent(wrapped=True, cpu=0.01, cpu_all=9000.0).confidence == "low"
    assert spent(wrapped=True, cpu=0.01, cpu_all=100.0).cause == "sigkill"


# ---------------------------------------------------------------------- stop, then kill


def test_sigterm_then_sigkill_after_the_docker_grace_period():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=30.0)
    b.signal(20.0, "SIGTERM").exit(30.02, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "term-then-kill" and d.confidence == "high"
    assert d.facts["stop_signal"] == "SIGTERM" and d.facts["grace"] == 10.02
    assert "kept running for 10.0 s after SIGTERM and then was killed by SIGKILL" in text_of(d)
    assert "default grace period of `docker stop` (10 s)" in text_of(d)
    assert "memory.events oom_kill stayed at 0 from the start to after the end" in text_of(d)
    assert any(KILL_UNSEEN in item for item in d.unseen)


def test_grace_period_of_thirty_seconds_is_named():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=60.0)
    b.signal(30.0, "SIGTERM").exit(60.1, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    assert "Kubernetes pods" in text_of(classify(b.build()))


def test_repeated_stop_signals_count_from_the_first_of_the_attempt():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=200.0)
    b.signal(10.0, "SIGINT")  # an earlier, unrelated attempt
    b.signal(150.0, "SIGTERM").signal(155.0, "SIGTERM")
    b.exit(180.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "term-then-kill"
    assert d.facts["grace"] == 30.0 and d.facts["stop_signal"] == "SIGTERM"


def test_ctrl_c_from_the_terminal_then_sigkill():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b.signal(8.0, "SIGINT", scope="group", to="nobody", tty=True)
    b.exit(10.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "term-then-kill" and d.facts["stop_signal"] == "SIGINT"
    assert "from the terminal, which sends it to the command as well" in text_of(d)


def test_stop_then_kill_when_whykilled_was_killed_too():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=30.0)
    b.signal(20.0, "SIGTERM")
    d = classify(b.build())
    assert d.cause == "term-then-kill" and d.confidence == "medium"
    assert d.facts["exit_recorded"] is False and d.facts["grace"] == 10.0
    assert "the record stops" in d.headline and "no exit entry" in d.headline
    assert "10.0 s later, killed whykilled, and the command with it" in d.summary
    assert "up to the last sample" in text_of(d)
    assert any("counters after the end" in item for item in d.unseen)


def test_a_hangup_may_have_been_meant_for_something_else():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).signal(4.0, "SIGHUP")
    gone = classify(b.build())  # whykilled was killed as well
    assert gone.cause == "term-then-kill" and gone.confidence == "low"
    d = classify(b.exit(10.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY).build())
    assert d.cause == "term-then-kill" and d.confidence == "medium"
    for diagnosis in (gone, d):
        assert "Some programs take SIGHUP for something else" in diagnosis.summary
    # With a SIGTERM beside it there is no doubt, and that one counts.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).signal(4.0, "SIGHUP").signal(8.0, "SIGTERM")
    d = classify(b.exit(10.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY).build())
    assert d.confidence == "high" and d.facts["stop_signal"] == "SIGTERM"
    assert d.facts["grace"] == 2.0 and "something else" not in d.summary


def test_other_signals_before_a_kill_are_listed():
    # As with Slurm's --signal=USR1@60: the job saves its state, and is killed later.
    saved = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(saved).signal(9.0, "SIGUSR1")
    gone = classify(saved.build())  # whykilled was killed as well
    assert gone.cause == "vanished"
    d = classify(saved.exit(10.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY).build())
    assert d.cause == "sigkill" and d.confidence == "high"
    for text, what in ((text_of(gone), "end"), (text_of(d), "kill")):
        assert "recorded no signal" not in text
        assert f"whykilled passed no stop request on before the {what}" in text
        assert "whykilled received SIGUSR1" in text


def test_a_record_with_no_reading_from_after_the_end_says_so():
    # The disk was full, and the last entry could not be written.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    d = classify(steady(b).exit(10.0, signal=9).build())
    assert d.cause == "unknown" and d.confidence == "low"
    assert "no reading of the kernel's OOM-kill counters from after the end" in d.summary
    assert "the OOM killer had killed no process of this cgroup by then" in text_of(d)
    assert "had killed nothing on this host by the last sample" in text_of(d)
    short = host(300 * MIB, swap_total=2 * GIB, swap_free=20 * MIB)
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    b.sample(9.9, mem=11 * GIB, cg=cg(11 * GIB, None), host=short)
    d = classify(b.exit(10.0, signal=9).build())
    assert d.cause == "oom-host" and d.confidence == "low"
    assert "were not read after the end" in d.summary


def test_the_last_of_many_signals_are_listed():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=30.0)
    for t in range(1, 11):
        b.signal(float(t), "SIGUSR1")  # as a program that prints its progress gets them
    b.signal(20.0, "SIGTERM").exit(30.02, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "term-then-kill"
    lines = [line for line in d.evidence if "signal" in line or "received" in line]
    assert "5 earlier signals that whykilled received are not listed here" in lines[0]
    assert [line.split()[2] for line in lines[1:]] == ["SIGUSR1"] * 5 + ["SIGTERM"]
    # Of very many signals the record holds only the last ones.
    for event in b.events:
        if event["k"] in ("signal", "passed"):
            event["n"] += 4000
    text = text_of(classify(b.build()))
    assert "4005 earlier signals that whykilled received are not listed here" in text


def test_an_oom_kill_before_the_stop_request_is_not_the_cause_of_the_end():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=14.5)
    for t in (15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0, 18.5, 19.0, 19.5, 20.0):
        b.sample(t, mem=60 * MIB, cg=cg(70 * MIB, oom_kill=1, oom=1), host=ROOMY)
    b.signal(17.0, "SIGTERM")
    b.exit(20.2, signal=9).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "term-then-kill"
    assert "memory.events oom_kill rose by 1 earlier in the run" in text_of(d)
    assert "but not at the end" in text_of(d)


def test_an_oom_kill_during_the_grace_period_is_the_cause():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b, until=20.0)
    b.signal(17.0, "SIGTERM")
    b.exit(20.2, signal=9).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup"
    assert "whykilled received SIGTERM" in text_of(d)


# --------------------------------------------------------------- SIGKILL by a process


def test_sigkill_on_linux_with_counters():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "high"
    assert "A process sent SIGKILL to the command" in d.summary
    assert "memory.events oom_kill stayed at 0 from the start to after the end" in text_of(d)
    assert "/proc/vmstat oom_kill stayed at 0" in text_of(d)
    assert "memory.max is 256.0 MiB; memory.current was 80.0 MiB (31%)" in text_of(d)
    assert "whykilled recorded no signal before the kill" in text_of(d)
    assert any(KILL_UNSEEN in item for item in d.unseen)


def test_sigkill_ignores_samples_of_the_dying_process():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, until=9.5, usage=4 * GIB, limit=None)
    b.sample(10.0, mem=900 * MIB, cg=cg(1 * GIB, None), host=ROOMY)  # half torn down
    b.sample(10.1, mem=0, cg=cg(200 * MIB, None), host=ROOMY)
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB, None), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill"
    text = text_of(d)
    assert (
        "memory.current was 4.0 GiB 0.70 s before the end, before the dying process gave "
        "its memory back" in text
    )
    assert "process tree RSS was 4.0 GiB 0.70 s before the end, before the dying" in text


def test_sigkill_long_after_an_earlier_oom_kill_of_a_worker():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=5.0)
    for i in range(11, 201):
        b.sample(i * 0.5, mem=70 * MIB, cg=cg(80 * MIB, oom_kill=1, oom=1), host=ROOMY)
    b.exit(100.2, signal=9).final(cg=cg(30 * MIB, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill"
    assert "rose by 1 earlier in the run (1 min 34 s before the end) and not again" in text_of(d)


def test_sigkill_with_only_the_machine_wide_counter():
    b = RecordBuilder(cgroup=None).baseline(host=ROOMY)
    steady(b, cgroup=False).exit(10.2, signal=9).final(host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "high"


def test_sigkill_on_macos_is_medium_confidence():
    calm = {"total": 16 * GIB, "pressure": 1, "free_pct": 61}
    b = RecordBuilder(platform="darwin").baseline(host=calm)
    for i in range(1, 11):
        b.sample(i * 0.5, mem=40 * MIB, host=calm)
    b.exit(5.2, signal=9).final(host=calm)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "macOS memory pressure level was normal" in text_of(d)
    assert any("macOS has none" in item for item in d.unseen)
    assert any("does not read it on macOS" in item for item in d.unseen)


def test_sigkill_at_the_macos_warning_level_does_not_claim_calm_memory():
    warning = {"total": 16 * GIB, "pressure": 2, "free_pct": 34}
    b = RecordBuilder(platform="darwin").baseline(host=warning)
    for i in range(1, 11):
        b.sample(i * 0.5, mem=40 * MIB, host=warning)
    b.exit(5.2, signal=9).final(host=warning)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "low"
    assert d.title == "SIGKILL sent by a process"
    assert "warning level, one below critical" in d.summary
    assert "macOS memory pressure level was warning" in text_of(d)


def test_a_wrapper_that_ended_before_the_first_sample_on_macos():
    # No sample was taken while it ran, so the reading right after the end has to do.
    calm = {"total": 16 * GIB, "pressure": 1, "free_pct": 40}
    argv = ("sh", "-c", "sh -c 'kill -9 $$'; exit $?")
    b = RecordBuilder(platform="darwin", argv=argv).baseline(host=calm)
    b.exit(0.01, code=137).final(host=calm)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "low"
    assert "macOS memory pressure level was normal right after the end" in text_of(d)


def test_sigkill_under_critical_pressure_on_macos():
    critical = {"total": 16 * GIB, "pressure": 4, "free_pct": 3}
    b = RecordBuilder(platform="darwin").baseline(host={"total": 16 * GIB, "pressure": 1})
    for i in range(1, 11):
        b.sample(i * 0.5, mem=9 * GIB, host=critical)
    b.exit(5.2, signal=9).final(host=critical)
    d = classify(b.build())
    assert d.cause == "oom-host" and d.confidence == "low"
    assert "macOS reported critical memory pressure" in text_of(d)
    assert "No kernel counter was readable" in d.summary


def test_sigkill_while_memory_ran_out_but_the_kernel_killed_nothing():
    drained = host(300 * MIB, swap_total=2 * GIB, swap_free=20 * MIB, psi=63.0)
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, until=9.5, usage=9 * GIB, limit=None)
    b.sample(10.0, mem=11 * GIB, cg=cg(11 * GIB, None), host=drained)
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB, None), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "pressure-kill" and d.confidence == "medium"
    assert "host MemAvailable was down to 2% of RAM" in text_of(d)
    assert "host swap was 99% used" in text_of(d)
    assert "stalled on memory 63% of the time" in text_of(d)
    assert "systemd-oomd" in d.summary
    assert any("systemd-oomd" in item for item in d.checks)


# A host like a busy build machine: swap filled up earlier, and a fifth of RAM is available.
SWAP_FULL = host(int(1.4 * GIB), total=int(7.7 * GIB), swap_total=GIB, swap_free=85 * MIB)


def test_full_swap_alone_is_not_memory_running_out_for_a_job_that_holds_none_of_it():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None, swap=0), host=SWAP_FULL)
    steady(b, usage=15 * MIB, limit=None, host_reading=SWAP_FULL, swap=0)
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None, swap=0), host=SWAP_FULL)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert d.title == "SIGKILL sent by a process"
    assert "Host swap was nearly full, but this job held almost none of it" in d.summary
    assert (
        "host swap was 92% used, but the job's cgroup held 0 B of it and 18% of RAM was available"
        in text_of(d)
    )
    assert any("systemd-oomd" in item for item in d.checks)


def test_full_swap_counts_when_the_job_holds_a_share_of_it():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None, swap=0), host=SWAP_FULL)
    steady(b, usage=900 * MIB, limit=None, host_reading=SWAP_FULL, swap=300 * MIB)
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None, swap=0), host=SWAP_FULL)
    d = classify(b.build())
    assert d.cause == "pressure-kill" and d.confidence == "medium"
    assert "at the last sample host swap was 92% used" in text_of(d)
    assert "but the job's cgroup held" not in text_of(d)


def test_full_swap_counts_when_the_share_of_the_job_is_not_known():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=SWAP_FULL)
    steady(b, usage=15 * MIB, limit=None, host_reading=SWAP_FULL)  # no swap reading
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None), host=SWAP_FULL)
    assert classify(b.build()).cause == "pressure-kill"
    shared = dict(CG2, own=False)  # the reading belongs to a parent that other jobs share
    b = RecordBuilder(cgroup=shared).baseline(cg=cg(20 * MIB, None, swap=0), host=SWAP_FULL)
    steady(b, usage=15 * MIB, limit=None, host_reading=SWAP_FULL, swap=0)
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None, swap=0), host=SWAP_FULL)
    assert classify(b.build()).cause == "pressure-kill"


def test_sigkill_near_the_cgroup_limit_without_a_kernel_kill():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, usage=250 * MIB, anon=240 * MIB, file=4 * MIB, shmem=0)
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "pressure-kill"
    assert "memory outside the page cache was at 96% of its limit" in text_of(d)


def test_a_cgroup_full_of_page_cache_is_not_memory_pressure():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, usage=255 * MIB, anon=30 * MIB, file=220 * MIB, shmem=0, hits=5000)
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB, hits=5010), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "high"


def test_sigkill_with_nothing_to_go_on_is_unknown():
    b = RecordBuilder(cgroup=None).baseline()
    for i in range(1, 11):
        b.sample(i * 0.5, mem=40 * MIB)
    b.exit(5.2, signal=9).final()
    d = classify(b.build())
    assert d.cause == "unknown" and d.confidence == "low"
    assert "exposed nothing that separates" in d.summary


def test_wrapper_reports_137_with_calm_counters():
    b = RecordBuilder(argv=("sh", "run.sh")).baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.2, code=137).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert "sent SIGKILL to a process of the job" in d.summary


def test_docker_client_reports_137_and_the_job_ran_out_of_sight():
    calm = {"total": 16 * GIB, "pressure": 1}
    argv = ("docker", "run", "--memory=256m", "img", "python", "train.py")
    b = RecordBuilder(platform="darwin", argv=argv).baseline(host=calm)
    for i in range(1, 11):
        b.sample(i * 0.5, mem=30 * MIB, host=calm)
    b.exit(5.2, code=137).final(host=calm)
    d = classify(b.build())
    assert d.cause == "unknown" and d.confidence == "low"
    assert "`docker` reported that the process it waited for was killed" in d.summary
    assert "inside the container" in d.unseen[0]
    assert any("whykilled run -- python train.py" in item for item in d.checks)


def test_wrapper_reports_137_and_an_oom_kill_happened_in_another_cgroup():
    argv = ("sudo", "docker", "run", "--memory=256m", "img")
    b = RecordBuilder(argv=argv).baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.2, code=137).final(cg=cg(30 * MIB), host=host(8 * GIB, oom_kill=1))
    d = classify(b.build())
    assert d.cause == "oom-unattributed" and d.confidence == "low"
    assert "/proc/vmstat oom_kill rose from 0 to 1 on this machine" in text_of(d)
    assert "the process that was killed ran in another cgroup" in text_of(d)
    assert "this machine as the command ended, in a cgroup other than this job's own" in d.summary


@pytest.mark.parametrize(
    "argv, gap, cause",
    [
        (("bash", "train.sh"), 2.0, "oom-unattributed"),
        (("bash", "train.sh"), 20.0, "sigkill"),
        (("docker", "run", "img"), 20.0, "oom-unattributed"),  # it was slow to say so, perhaps
        (("bash", "train.sh"), 40.0, "sigkill"),
    ],
)
def test_exit_code_137_some_time_after_an_oom_kill_in_another_cgroup(argv, gap, cause):
    b = RecordBuilder(argv=argv).baseline(cg=cg(20 * MIB), host=ROOMY)
    risen = {**ROOMY, "oom_kill": 1}
    for i in range(1, 121):
        at = i * 0.5
        b.sample(at, mem=60 * MIB, cg=cg(80 * MIB), host=risen if at >= 60.5 - gap else ROOMY)
    d = classify(b.exit(60.5, code=137).final(cg=cg(30 * MIB), host=risen).build())
    assert d.cause == cause
    when = f"{fmt_secs(gap)} before the end"
    if cause == "oom-unattributed":
        assert d.confidence == "low"
        assert f"killed a process on this machine {when}, in a cgroup other than" in d.summary
        return
    assert f"/proc/vmstat oom_kill rose by 1 on the host during the run, the last time {when}" in (
        text_of(d)
    )
    assert "The record shows no out-of-memory kill of this job" in d.summary
    # The script may have started that process in a container, and cleaned up after it.
    known = f"The OOM killer killed a process outside of this job's cgroup {when}. If the command"
    assert (known in d.summary) is (gap < 30)
    assert d.confidence == ("low" if gap < 30 else "medium")
    assert any("docker inspect" in item for item in d.checks) is (gap < 30)


SHORT = host(300 * MIB)  # hardly any memory is left


@pytest.mark.parametrize(
    "case, said, levels",
    [
        ({}, "The record shows no out-of-memory kill", ("medium", "low")),
        ({"stop": 20.0}, "waited 20.0 s, and then sent SIGKILL", ("high", "medium")),
        ({"stop": 5.0}, "waited 5.00 s, and then sent SIGKILL", ("high", "medium")),
        ({"cpu": 1800.3}, "CPU time", ("medium", "low")),
        ({"mem": 11 * GIB, "seen": SHORT}, "while memory was running out", ("medium", "low")),
        ({"mem": 15 * MIB, "seen": SHORT}, "it was an unlikely pick", ("low", "low")),
        ({"mem": 15 * MIB, "seen": SWAP_FULL}, "Host swap was nearly full", ("low", "low")),
        ({"read_after": False}, "no reading of the kernel's OOM-kill counters", ("low", "low")),
    ],
)
def test_an_oom_kill_in_another_cgroup_is_named_beside_every_other_cause(case, said, levels):
    # Only the first of these reports had it. The stop requests come before and after the kill.
    seen, mem = case.get("seen", ROOMY), case.get("mem", 60 * MIB)
    for kills, confidence in enumerate(levels):
        b = RecordBuilder(argv=("bash", "train.sh")).baseline(cg=cg(mem, None, swap=0), host=seen)
        for i in range(1, 121):
            host_reading = {**seen, "oom_kill": kills if i > 100 else 0}
            b.sample(i * 0.5, mem=mem, cg=cg(mem, None, swap=0), host=host_reading)
        if "stop" in case:
            b.signal(60.5 - case["stop"])
        b.exit(60.5, code=137, cpu_limit=1800, cpu=0.01, cpu_all=case.get("cpu", 5.0))
        if case.get("read_after", True):
            b.final(cg=cg(mem, None, swap=0), host={**seen, "oom_kill": kills})
        d = classify(b.build())
        assert said in d.summary and d.confidence == confidence
        named = "outside of this job's cgroup 10.0 s before the end. If the command had started"
        assert (named in d.summary) is bool(kills)
        assert any("docker inspect" in item for item in d.checks) is bool(kills)


@pytest.mark.parametrize(
    "own, where, check",
    [
        (1, "of this job's cgroup", "Raise the memory limit"),
        (0, "outside of this job's cgroup", "Run whykilled inside the container"),
        (None, "on this machine", "On the host, `dmesg -T"),
    ],
)
def test_an_oom_kill_before_a_stop_request_can_be_what_exit_code_137_tells_of(own, where, check):
    # A script waits for a worker, goes on after its OOM kill, is asked to stop, and leaves with
    # the exit code of the worker. /proc/vmstat counts the kills of every cgroup.
    def job(end) -> RecordBuilder:
        def reading(t):
            risen = t >= 10.0
            own_cgroup = {} if own is None else {"cg": cg(80 * MIB, oom_kill=own * risen)}
            return {**own_cgroup, "host": {**ROOMY, "oom_kill": int(risen)}}

        b = RecordBuilder(argv=("bash", "train.sh")).baseline(**reading(0.0))
        for i in range(1, 30):
            b.sample(i * 0.5, mem=60 * MIB, **reading(i * 0.5))
        return b.signal(12.5).exit(14.8, **end).final(**reading(14.8))

    d = classify(job({"code": 137}).build())
    assert (d.cause, d.confidence) == ("term-then-kill", "medium")
    named = f"The OOM killer killed a process {where} 4.80 s before the end. If the command had "
    assert named in d.summary and "sent SIGKILL to a process of the job." in d.summary
    assert "2.30 s after SIGTERM and then left with exit code 137" in text_of(d)
    assert any(item.startswith(check) for item in d.checks)
    # An end by the signal itself is that of the command, which went on after the OOM kill.
    d = classify(job({"signal": 9}).build())
    assert d.cause == "term-then-kill" and "The OOM killer killed" not in d.summary


# ---------------------------------------------------------- the record simply stops


def test_everything_vanished_at_once():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "medium"
    assert "stopped at once" in d.summary
    assert d.facts["exit_recorded"] is False and d.facts["signal"] is None


def test_everything_vanished_while_memory_was_short_does_not_claim_calm_memory():
    stalled = host(4 * GIB, psi=71.0)  # a quarter of RAM available, tasks stalled on memory
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, host_reading=stalled)
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "everything was stopped at once, with no warning"
    assert "a kill for memory is possible" in d.summary
    assert "tasks on the host were stalled on memory 71% of the time" in text_of(d)
    assert any("systemd-oomd" in item for item in d.checks)
    # One list of what else fits, ending with a SIGKILL to whykilled alone where the
    # command dies with it.
    assert d.summary.endswith(
        "The record cannot tell that from a SIGKILL to the whole container, the machine "
        "going away, or a SIGKILL to whykilled alone, which the command dies with."
    )


def test_without_pdeathsig_a_kill_of_whykilled_alone_is_not_among_what_fits():
    stalled = host(4 * GIB, psi=71.0)
    b = RecordBuilder(pdeathsig=False).baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, host_reading=stalled)
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 9.9])  # the job ended with whykilled
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "everything was stopped at once, with no warning"
    assert d.summary.endswith(
        "The record cannot tell that from a SIGKILL to the whole container or the machine "
        "going away."
    )


def test_a_record_that_cannot_tell_whether_the_job_ran_on_still_shows_memory_running_short():
    stalled = host(4 * GIB, psi=71.0)
    b = RecordBuilder(pdeathsig=False).baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, host_reading=stalled)  # no stack samples: nothing shows whether the job ran on
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "whykilled was stopped with no warning"
    assert "while memory was running short in the last samples" in d.summary
    assert "no sign of memory running out" not in d.summary
    assert "tasks on the host were stalled on memory 71% of the time" in text_of(d)
    assert any("systemd-oomd" in item for item in d.checks)


def test_what_came_while_whykilled_stood_still_is_not_in_the_record():
    # A machine short of memory gave whykilled no CPU time, or the kernel kept it waiting. The
    # job went on, and SIGTERM and SIGKILL may have come in that time.
    def run(until, reading=ROOMY):
        b = steady(RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY), host_reading=reading)
        b.py[100] = stack_samples(100, [1.0, 5.0, until])
        return classify(b.build())

    d = run(16.0)
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "everything was stopped at once"
    assert "There was no stop request in the record before it" in d.summary
    assert "But whykilled wrote nothing in its last 6.00 s, so a stop request" in d.summary
    assert "although the job ran on: a signal that came then is not in the record" in text_of(d)
    assert "recorded no signal" not in text_of(d)
    d = run(16.0, host(4 * GIB, psi=71.0))
    assert d.cause == "vanished" and "with no stop request in the record before it" in d.summary
    assert "wrote nothing in its last 6.00 s" in d.summary
    d = run(11.0)  # no longer than it takes between two samples
    assert d.confidence == "medium" and "with no warning" in d.title
    assert "wrote nothing" not in d.summary + text_of(d)


def test_everything_vanished_on_a_host_with_full_swap_that_the_job_did_not_hold():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None, swap=0), host=SWAP_FULL)
    steady(b, usage=15 * MIB, limit=None, host_reading=SWAP_FULL, swap=0)
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "medium"
    assert d.title == "everything was stopped at once, with no warning"
    assert "host swap was 92% used, but the job's cgroup held 0 B of it" in text_of(d)


def test_record_stops_at_the_limit_with_group_oom_kills_enabled():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY, static={"oom_group": 1})
    for i in range(1, 21):
        usage = int(LIMIT * (0.1 + 0.045 * i))
        b.sample(i * 0.5, mem=usage, cg=cg(usage, anon=usage - 6 * MIB, file=4 * MIB, shmem=0))
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "memory.oom.group is 1" in text_of(d)
    assert "inference from the last samples" in d.summary
    b.cut = True  # by a full disk: whykilled may have run on
    assert classify(b.build()).confidence == "low"


@pytest.mark.parametrize("where", ["own", "parent"])
def test_a_group_oom_kill_is_possible_although_no_sample_shows_it(where):
    # The kubelet's default on cgroup v2. A job that takes its memory in one go is killed
    # between two samples, and whykilled with it, so no counter is read afterwards.
    pod = "/sys/fs/cgroup/pod"
    static = {"oom_group": 1} if where == "own" else {"parents": [{"dir": pod, "oom_group": 1}]}
    b = steady(RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY, static=static))
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "everything was stopped at once, with no warning"
    assert "An out-of-memory kill fits as well" in d.summary
    assert "taken in one go does not show in the samples" in d.summary
    assert "no sign of memory" not in d.summary
    on = "" if where == "own" else f" on the parent cgroup {pod}"
    assert f"memory.oom.group is 1{on}: " in text_of(d)
    assert any("Reason: OOMKilled" in item for item in d.checks)
    # A stop request before the end explains it better.
    assert classify(b.signal(9.0, "SIGTERM").build()).cause == "term-then-kill"


def test_record_stops_at_the_limit_without_group_kills_is_a_weak_inference():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY, static={"oom_group": 0})
    steady(b, usage=250 * MIB, anon=244 * MIB, file=4 * MIB, shmem=0)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "low"


def test_record_stops_with_a_cgroup_full_of_page_cache():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY, static={"oom_group": 1})
    steady(b, usage=255 * MIB, anon=30 * MIB, file=220 * MIB, shmem=0)
    assert classify(b.build()).cause == "vanished"


def test_record_stops_with_tmpfs_filling_the_limit():
    # Shared memory is counted as page cache but cannot be dropped: /dev/shm fills limits.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY, static={"oom_group": 1})
    steady(b, usage=255 * MIB, anon=30 * MIB, file=221 * MIB, shmem=220 * MIB)
    assert classify(b.build()).cause == "oom-cgroup"


def test_record_stops_with_the_counter_already_risen():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    leak(b, until=9.5)
    b.sample(10.0, mem=250 * MIB, cg=cg(LIMIT, oom_kill=1, oom=1), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "killed processes of the job" in d.summary


def filling(*more, limit=100 * MIB, pace=162, **meta):
    """A record like those that systemd scopes left on Ubuntu 26.04: with 100 MiB allowed and
    two samples 0.5 s apart, it stops just before the memory is full."""
    b = RecordBuilder(**meta).baseline(cg=cg(14 * MIB, limit), host=ROOMY, static={"swap_max": 0})
    first = 14 * MIB
    b.sample(0.01, mem=2 * MIB, cg=cg(first, limit), host=ROOMY)
    now = int(first + 0.46 * pace * MIB)
    b.sample(0.47, mem=now - 8 * MIB, cg=cg(now, limit, anon=now - MIB, file=0), host=ROOMY)
    b.out(0.53, "holding 80 MiB")
    return b


def test_record_stops_on_the_way_to_the_limit():
    d = classify(filling().build())
    assert d.cause == "oom-cgroup" and d.confidence == "low"
    assert "about to reach its memory limit when the record stops" in d.summary
    assert "inference from the last samples" in d.summary
    assert (
        "at the pace of the last samples (162.0 MiB/s), the cgroup would have been at its limit "
        "0.07 s after the last one" in text_of(d)
    )
    # With a quarter of that pace it had two more samples to go.
    slow = classify(filling(pace=40).build())
    assert slow.cause == "vanished" and "at the pace" not in text_of(slow)
    # Without a limit there is nothing to reach.
    assert classify(filling(limit=None).build()).cause == "vanished"


def test_record_stops_right_after_systemd_s_stop_request():
    # The kernel had killed the command for memory. systemd then sent SIGTERM to the rest of
    # the unit, and the kernel killed whykilled as well, before the memory was free.
    d = classify(filling().signal(0.55, "SIGTERM", to=None).build())
    assert d.cause == "oom-cgroup" and d.confidence == "low"
    assert "whykilled received SIGTERM" in text_of(d)
    assert "which is no grace period. systemd sends SIGTERM to all processes" in text_of(d)
    # A stop request long before the end is a better reason than memory on its way to the limit.
    b = filling().signal(0.55, "SIGTERM").out(10.5, "still here")
    assert classify(b.build()).cause == "term-then-kill"
    # And without any sign of memory running out, a short one is still a stop request.
    b = filling(pace=10).signal(0.55, "SIGTERM", to=None)
    assert classify(b.build()).cause == "term-then-kill"


def here(monkeypatch, oom_kills, *log, of=lambda **meta: filling(**meta), pid_ns=MACHINE_PID_NS):
    """A run on this machine that left no end, when `why` finds this count of OOM kills and
    these last lines in the kernel log: (seconds after the start of the run, line), or a line
    alone for one that came right after the last sample."""
    lines = [line if isinstance(line, tuple) else (0.55, line) for line in log]

    class Log:
        def __init__(self, path="/dev/kmsg", past=False):
            assert past

        def read_new(self):
            return [(RecordBuilder.UP + t, line) for t, line in lines]

        def close(self):
            pass

    monkeypatch.setattr("whykilled.classify.read_host_linux", lambda: {"oom_kill": oom_kills})
    monkeypatch.setattr("whykilled.classify.KernelLog", Log)
    return of(**{**pid_space(), "pid_ns": pid_ns, "supervisor_pid": dead_pid()})


def killed(pid, name="python", kind="Memory cgroup out of memory"):
    return f"{kind}: Killed process {pid} ({name}) total-vm:176244kB, anon-rss:88388kB"


def later(b, seconds=10.0):
    return classify(b.build(), now=b.START + 0.47 + seconds)


def test_the_kernel_log_tells_later_who_was_killed(monkeypatch):
    log = [(-90.0, killed(100, "cron")), (-90.0, "oom_reaper: reaped process 100 (cron)")]
    b = here(monkeypatch, 1, *log, killed(100))
    d = later(b)
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert "killed the command because the cgroup reached its memory limit of 100.0" in d.summary
    assert "the kernel log names pid 100 (python), the command itself" in d.evidence
    assert f'kernel log: "{killed(100)}"' in d.evidence
    assert "cron" not in text_of(d)  # an earlier kill, of a process that had the same id
    assert not any("kernel log" in item or KILL_UNSEEN in item for item in d.unseen)

    b = here(monkeypatch, 2)
    pid = b.meta["supervisor_pid"]
    log = [killed(100), killed(pid, "whykilled")]
    b = here(monkeypatch, 2, *log)
    b.meta["supervisor_pid"] = pid
    d = later(b)
    assert d.cause == "oom-cgroup" and d.confidence == "high"
    assert f"the kernel log names pid {pid} as well, which was whykilled itself" in d.evidence
    assert "killed the command" in d.summary
    assert "It killed whykilled as well, which happens while the memory" in d.summary
    b.events[0]["static"]["oom_group"] = 1
    d = later(b)
    assert "as well, because memory.oom.group has it kill all processes of the cg" in d.summary
    assert any(line.startswith("memory.oom.group is 1: ") for line in d.evidence)

    b = here(monkeypatch, 1, killed(pid, "whykilled", "Out of memory"))
    b.meta["supervisor_pid"] = pid
    d = later(b)
    assert d.cause == "oom-host" and "killed whykilled because the whole machine" in d.summary
    assert f"the kernel log names pid {pid}, which was whykilled itself" in d.evidence


def test_the_kernel_log_tells_later_why_whykilled_is_gone(monkeypatch):
    pid = here(monkeypatch, 1).meta["supervisor_pid"]
    line = killed(pid, "whykilled", "Out of memory")
    b = here(monkeypatch, 1, line)
    b.meta["supervisor_pid"] = pid
    b.py[555] = stack_samples(555, [0.1, 0.4, 9.0], ppid=b.child_pid)  # it ran on
    d = later(b)
    assert d.cause == "supervisor-gone"
    assert f'the kernel log names pid {pid}, which was whykilled: "{line}"' in d.evidence


def test_a_kernel_log_with_other_process_ids_names_nobody(monkeypatch):
    # In a container the ids in the record are not those in the log.
    d = later(here(monkeypatch, 1, killed(100), pid_ns="pid:[4026539999]"), 9000.0)
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "names pid" not in text_of(d)
    assert "the kernel log says whom it killed: pid 100 (python). These are ids on the" in text_of(
        d
    )
    # But the log tells when it was, and here that was too late for this run.
    late = (3600.0, killed(100))
    d = later(here(monkeypatch, 1, late, pid_ns="pid:[4026539999]"), 9000.0)
    assert d.cause == "vanished"
    assert "it acted only later" in d.summary and "that was 59 min 5" in text_of(d)


def test_the_kernel_log_clears_the_oom_killer_when_it_killed_others(monkeypatch):
    # The memory was about to reach the limit when the record stops, and a minute later `why`
    # finds that the kernel has killed something for memory. That was the browser.
    d = later(here(monkeypatch, 1, killed(31337, "chrome")))
    assert d.cause == "vanished" and d.confidence == "medium"
    assert "kernel's OOM killer did not do it: by the kernel log, it killed other" in d.summary
    assert (
        "the kernel log says whom it killed: pid 31337 (chrome). Neither the command nor "
        "whykilled is among them" in text_of(d)
    )
    # The names are those of the kills that can have to do with the end.
    more = [(900.0, killed(4711, "cc1plus")), (900.5, killed(4712, "cc1plus"))]
    d = later(here(monkeypatch, 3, killed(31337, "chrome"), *more), 1000.0)
    assert d.cause == "vanished" and "cc1plus" not in text_of(d)
    assert (
        "the kernel log says whom it killed within a minute of the last sample: pid 31337 "
        "(chrome). Neither the command nor whykilled is among them. It killed 2 more later"
    ) in text_of(d)
    # A line is missing, so the other kill can have been that of the command.
    d = later(here(monkeypatch, 2, killed(31337, "chrome")))
    assert d.cause == "oom-cgroup" and "chrome" not in text_of(d)
    # Memory was short on the machine: a watchdog is possible, and the kernel is not.
    full = lambda **meta: leak(filling(**meta), limit=100 * MIB)  # noqa: E731
    d = later(here(monkeypatch, 1, (10.2, killed(31337, "chrome")), of=full), 60.0)
    assert d.cause == "vanished"
    assert "not by the kernel's OOM killer: by the kernel log, it killed other" in d.summary


@pytest.mark.parametrize("whom", ["command", "whykilled"])
def test_a_process_id_that_was_used_again_is_not_that_of_the_run(monkeypatch, whom):
    week = 7 * 86400.0
    b = here(monkeypatch, 1)
    pid = {"command": 100, "whykilled": b.meta["supervisor_pid"]}[whom]
    for t, cause in ((week, "vanished"), (5.0, "oom-cgroup")):
        b = here(monkeypatch, 1, (t, killed(pid, "cron")))
        b.meta["supervisor_pid"] = pid if whom == "whykilled" else b.meta["supervisor_pid"]
        d = later(b, week + 60.0)
        assert d.cause == cause, d
        assert (f"names pid {pid}" in text_of(d)) is (cause == "oom-cgroup")
    # The clock of the log can include the time that the machine slept before the run. What
    # looks like 20 min later may have been right after the end then.
    b = here(monkeypatch, 1, (1200.0, killed(pid, "cron")))
    b.meta["supervisor_pid"] = pid if whom == "whykilled" else b.meta["supervisor_pid"]
    assert later(b, week).cause == "vanished"
    b.samples[-1]["slept"] = 1190.0
    assert later(b, week).cause == "oom-cgroup"


def test_after_weeks_the_clock_of_the_kernel_log_is_as_far_off_as_ntp_has_moved_it(monkeypatch):
    # The counter has two kills since the last sample, and the log one of them and one from
    # three minutes earlier: a line is missing. After 30 days the clocks can be 20 min apart,
    # but the record says that it is 0.2 s here.
    monkeypatch.setattr(RecordBuilder, "UP", 30 * 86400.0)
    log = [(-180.0, killed(100, "cron")), killed(31337, "chrome")]
    for drift, named in ((None, True), (0.2, False), (-0.2, False), (400.0, True)):
        b = here(monkeypatch, 2, *log)
        if drift is not None:
            b.samples[-1]["drift"] = drift
        assert ("names pid 100 (cron)" in text_of(later(b))) is named, drift


def test_an_old_oom_kill_of_a_worker_is_not_why_a_run_left_no_end(monkeypatch):
    def run(end):
        return here(
            monkeypatch, 1, of=lambda **meta: with_a_worker(end=end, **{**meta, "pid_ns": None})
        )

    b = run(end=60.0)  # 40 s after the worker was gone
    d = classify(b.build(), now=b.START + 70.0)
    assert d.cause == "vanished" and d.confidence == "medium"
    assert "rose by 1 earlier in the run (40.0 s before the end) and not again" in text_of(d)
    # When everything stops with that kill, whatever watches over the job has stopped it.
    b = run(end=20.0)
    d = classify(b.build(), now=b.START + 70.0)
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "killed a process of the job because the cgroup reached" in d.summary
    assert "The record stops right after that" in d.summary
    assert "the kernel log names pid 555 (python), a process of this job" in d.evidence
    # The kernel log has that kill, and no other one: the command itself was not killed so.
    b = run(end=20.0)
    b.rec = None
    b.events[-1]["line"] = killed(777, "sh")
    d = classify(b.build(), now=b.START + 70.0)
    assert d.cause == "vanished", d


def test_without_a_cgroup_the_record_can_stop_with_the_machine_s_kill_of_the_command():
    # No file of a cgroup can be read. The last sample has the machine's OOM kill, and that
    # the command had been sent SIGKILL. No kernel log.
    b = RecordBuilder(cgroup=None).baseline(host=ROOMY)
    steady(b, until=9.5, cgroup=False)
    b.sample(10.0, mem=80 * MIB, host=host(8 * GIB, oom_kill=1), dying=True)
    d = classify(b.build())
    assert d.cause == "oom-unattributed" and d.confidence == "medium"
    assert "killed the command" in d.summary
    assert "and the command had been sent SIGKILL by then" in text_of(d)
    b.samples[-1]["dying"] = None  # not known: then it can have been another process
    d = classify(b.build())
    assert d.cause == "oom-unattributed" and "killed a process on this machine" in d.summary
    assert "nothing ties that kill to this job by name" in text_of(d)
    b.samples[-1]["dying"] = False
    d = classify(b.build())
    assert d.cause == "vanished"


def test_a_kill_that_only_its_moment_ties_to_the_command_is_no_more_than_probable():
    # No file of a cgroup can be read, and the machine's counter rises just as the command ends.
    for dying, said in ((None, "probably killed the command"), (True, "killer killed the command")):
        b = steady(RecordBuilder(cgroup=None).baseline(host=ROOMY), until=9.5, cgroup=False)
        b.sample(10.0, mem=80 * MIB, host=host(8 * GIB, oom_kill=int(bool(dying))), dying=dying)
        b.exit(10.2, signal=9).final(host=host(8 * GIB, oom_kill=1))
        d = classify(b.build())
        assert d.cause == "oom-unattributed" and d.confidence == "medium"
        assert said in d.summary, d.summary


def asked_after(kills, sig=10.2, seen=10.5, cgroup=CG2, **meta):
    """A worker, pid 555, of a job in a systemd unit is OOM-killed, and systemd asks the unit
    to stop at `sig` s, when the cgroup and the machine had counted `kills`. The samples show
    the kill from `seen` on, up to 12 s."""
    b = RecordBuilder(cgroup=cgroup, **meta)
    b.baseline(cg=cg(20 * MIB) if cgroup else None, host=ROOMY)
    for i in range(1, 25):
        t = i * 0.5
        count = int(t >= seen)
        reading = cg(LIMIT, oom_kill=count, oom=count) if cgroup else None
        top = [[100, 60 * MIB, "python"], [555, 190 * MIB, "python"]]
        # The command had not been sent SIGKILL when the kill showed.
        more = {"dying": False} if t - 0.5 < seen <= t else {}
        b.sample(t, mem=250 * MIB, cg=reading, host=host(8 * GIB, oom_kill=count), top=top, **more)
    if sig is not None:
        b.signal(sig, "SIGTERM", scope="all", to="nobody", kills=kills)
    return b


def left(b, t, **exit):
    """The end at that time, without the samples that came later."""
    b.samples = [row for row in b.samples if row["t"] <= b.START + t]
    risen = cg(20 * MIB, oom_kill=1, oom=1) if b.meta["cgroup"] else None
    return classify(b.exit(t, **exit).final(cg=risen, host=host(8 * GIB, oom_kill=1)).build())


STOPPED_FOR_OOM = "cgroup out-of-memory kill, and then a stop request (SIGTERM)"


@pytest.mark.parametrize(
    "end, how",
    [
        ({"code": 0}, "After another 1.00 s the command left with exit code 0."),
        ({"code": 143}, "After another 1.00 s the command left with exit code 143."),
        ({"signal": 15}, "After another 1.00 s the command was ended by SIGTERM."),
        ({"signal": 9}, "After another 1.00 s the command was ended by SIGKILL."),
        (None, "The record stops after another 1.00 s."),
    ],
)
def test_a_stop_request_right_after_an_oom_kill_comes_from_it(end, how):
    b = asked_after([1, 1])
    if end is None:
        b.samples = [row for row in b.samples if row["t"] <= b.START + 11.0]
        d = classify(b.out(11.2, "still here").build())
    else:
        d = left(b, 11.2, **end)
    assert d.cause == "oom-cgroup" and d.confidence == "medium" and d.title == STOPPED_FOR_OOM
    assert "OOM killer killed a process of this cgroup because the cgroup reached" in d.summary
    assert "A stop request (SIGTERM) came right after that kill. systemd sends one" in d.summary
    assert d.summary.endswith(how)
    assert [line for line in d.evidence if "memory.events oom_kill" in line] == [
        "memory.events oom_kill rose from 0 to 1 in the 0.20 s before SIGTERM came"
    ]
    assert "whykilled received SIGTERM" in text_of(d)
    assert "`systemctl show -p OOMPolicy <unit>`" in d.checks[-1]
    assert d.facts["stop_signal"] == "SIGTERM" and d.facts["grace"] == 1.0
    assert "memory.current was 256.0 MiB (100%)" in text_of(d)  # as it was before the kill


def test_a_stop_request_after_an_oom_kill_is_followed_by_sigkill_when_nobody_leaves():
    b = asked_after([1, 1])
    for i in range(25, 201):
        reading = cg(60 * MIB, oom_kill=1, oom=1)
        b.sample(i * 0.5, mem=50 * MIB, cg=reading, host=host(8 * GIB, oom_kill=1))
    d = left(b, 100.2, signal=9)
    assert d.cause == "oom-cgroup" and d.title == STOPPED_FOR_OOM
    assert "a gap of about 90 s is the default grace period of systemd units" in text_of(d)
    # What the evidence quotes is the state before the kill, and not that of 90 s later.
    assert "memory.current was 256.0 MiB (100%) 1 min 30 s before the end" in text_of(d)


def test_a_stop_request_that_went_straight_to_the_command_after_an_oom_kill():
    d = left(asked_after(None, sig=None, seen=99.0), 10.2, signal=15)
    assert d.cause == "oom-cgroup" and d.title == STOPPED_FOR_OOM and d.confidence == "medium"
    assert "memory.events oom_kill rose from 0 to 1 in the 0.20 s before the end" in d.evidence
    assert d.summary.endswith("SIGTERM ended the command.")


def test_an_oom_kill_that_a_stop_request_does_not_come_from():
    def cause(b):
        d = left(b, 11.2, code=0)
        assert d.cause == "oom-cgroup" or d.title == "stopped on request (SIGTERM)"
        return d.cause

    assert cause(asked_after([1, 1])) == "oom-cgroup"
    # The kill came after the request, as when a job saves its state and that takes memory.
    assert cause(asked_after([0, 0])) == "stopped"
    # The request came 1.7 s after the kill had been seen, so it is somebody else's.
    assert cause(asked_after([1, 1], seen=8.5)) == "stopped"
    assert cause(asked_after([1, 1], seen=9.5)) == "oom-cgroup"
    # Nothing stopped the job for the first kill, so nothing did for the second one either.
    b = asked_after([2, 2])
    for row in b.samples[8:]:
        row["cg"]["ev"]["oom_kill"] += 1
    assert cause(b) == "stopped"
    # In a record without the count at the request, the samples around it have to do.
    b = asked_after(None)
    d = left(b, 11.2, code=0)
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    span = "between the readings 0.20 s before and 0.30 s after SIGTERM came"
    assert f"memory.events oom_kill rose from 0 to 1 {span}" in d.evidence


def test_how_sure_it_is_that_a_stop_request_came_from_an_oom_kill():
    kill = "Memory cgroup out of memory: Killed process {} total-vm:9kB"
    # The cgroup is one that other jobs may share.
    d = left(asked_after([1, 1], cgroup=dict(CG2, own=False)), 11.2, code=0)
    assert d.cause == "oom-cgroup" and d.confidence == "low"
    # Only the machine's counter shows the kill, and it can have been for anything.
    d = left(asked_after([None, 1], cgroup=None), 11.2, code=0)
    assert d.cause == "oom-unattributed" and d.confidence == "low"
    assert "killed a process on this machine" in d.summary
    # The kernel log can tell.
    log = {"kernel_log": "readable", "cgroup": None}
    d = left(asked_after([None, 1], **log).kmsg(10.5, kill.format("555 (python)")), 11.2, code=0)
    assert d.cause == "oom-cgroup" and d.confidence == "medium"
    assert "the kernel log names pid 555 (python), a process of this job" in d.evidence
    d = left(asked_after([None, 1], **log).kmsg(10.5, kill.format("31337 (x)")), 11.2, code=0)
    assert d.cause == "stopped"


def test_the_machine_s_counter_rules_an_oom_kill_out_later(monkeypatch):
    for of in (filling, lambda **meta: leak(RecordBuilder(**meta).baseline(host=ROOMY))):
        d = later(here(monkeypatch, 0, of=of), seconds=3600.0)
        assert d.cause == "vanished", d
        assert "/proc/vmstat oom_kill is still 0 now, " in text_of(d)
        assert text_of(d).count("/proc/vmstat") == 1
        assert "has killed nothing on this machine since, this job included" in text_of(d)
        assert "out-of-memory" not in d.summary
        assert not any("counters after the end" in item for item in d.unseen)
    assert "kernel's OOM killer did not do it" in later(here(monkeypatch, 0)).summary
    # Memory was short, and it was not the kernel: that leaves a watchdog.
    b = here(monkeypatch, 0, of=lambda **meta: leak(filling(**meta), limit=100 * MIB))
    d = later(b, seconds=60.0)
    assert d.cause == "vanished" and "a memory watchdog such as systemd-oomd" in d.summary


@pytest.mark.parametrize(
    ("signs", "group", "seconds", "cause", "confidence"),
    [
        ("near", 0, 10.0, "oom-cgroup", "medium"),
        ("near", 0, 9000.0, "oom-cgroup", "low"),
        ("near", 1, 9000.0, "oom-cgroup", "medium"),
        ("none", 1, 10.0, "oom-cgroup", "medium"),
        ("none", 1, 9000.0, "vanished", "low"),
        ("none", 0, 10.0, "vanished", "low"),
        ("none", 0, 9000.0, "vanished", "low"),
    ],
)
def test_the_machine_s_counter_has_risen_since(
    monkeypatch, signs, group, seconds, cause, confidence
):
    pace = 162 if signs == "near" else 10
    b = here(monkeypatch, 3, of=lambda **meta: filling(pace=pace, **meta))
    b.events[0]["static"]["oom_group"] = group
    d = later(b, seconds)
    assert (d.cause, d.confidence) == (cause, confidence), d
    assert "/proc/vmstat oom_kill has risen from 0 to 3 since the last sample" in text_of(d)
    # The count is not one of processes: a group kill counts its first victim twice.
    assert f"has acted on this machine in the {fmt_secs(seconds)} up to now" in text_of(d)
    if group and cause != "vanished":  # the two lines that make the case stand together
        (at,) = [i for i, line in enumerate(d.evidence) if "oom_kill has risen" in line]
        assert d.evidence[at + 1].startswith("memory.oom.group is 1: ")
    if cause == "vanished":
        assert "An out-of-memory kill is possible all the same" in d.summary
        assert d.title == "everything was stopped at once, with no warning"
    b.cut = True  # by a full disk: whykilled may have run on
    assert later(b, seconds).confidence == "low"


@pytest.mark.parametrize(
    ("kills", "seconds", "cause", "confidence"),
    [
        (0, 10.0, "vanished", "low"),
        (1, 10.0, "oom-host", "medium"),
        (1, 9000.0, "oom-host", "low"),
        (None, 10.0, "oom-host", "low"),
    ],
)
def test_the_counter_of_a_machine_that_was_out_of_memory(
    monkeypatch, kills, seconds, cause, confidence
):
    def full(**meta):
        b = RecordBuilder(cgroup=None, **meta).baseline(host=ROOMY)
        return b.sample(0.47, mem=12 * GIB, host=host(30 * MIB))

    b = here(monkeypatch, kills, of=full)
    d = later(b, seconds)
    assert (d.cause, d.confidence) == (cause, confidence), d
    if kills == 0:
        assert "a memory watchdog such as systemd-oomd is possible" in d.summary
    else:
        assert "A host OOM kill, or the machine going down under memory pressure" in d.summary
        assert ("/proc/vmstat oom_kill has risen from 0 to 1" in text_of(d)) == bool(kills)


def test_the_machine_s_counter_says_nothing_about_another_machine(monkeypatch):
    b = here(monkeypatch, 5, killed(100))
    b.meta["boot_id"] = "0f1e"  # or about this one before it was restarted
    d = later(b, 9000.0)
    assert d.cause == "oom-cgroup" and d.confidence == "low" and "since the" not in text_of(d)
    assert "the kernel's counters after the end: whykilled was not running then" in d.unseen


def test_record_stops_with_the_host_out_of_memory():
    b = RecordBuilder(cgroup=None).baseline(host=ROOMY)
    steady(b, until=9.5, cgroup=False)
    b.sample(10.0, mem=12 * GIB, host=host(30 * MIB))
    d = classify(b.build())
    assert d.cause == "oom-host" and d.confidence == "low"


def test_record_stops_with_the_host_out_of_memory_and_a_small_job():
    # The job held little of the memory in use, so a docker kill fits as well as an OOM kill.
    b = RecordBuilder(cgroup=None).baseline(host=ROOMY)
    steady(b, until=9.5, cgroup=False)
    b.sample(10.0, mem=60 * MIB, host=host(30 * MIB))
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "everything was stopped at once, with no warning"
    assert "the job's processes held 60.0 MiB of the 16.0 GiB in use on the host" in text_of(d)
    assert any("dmesg" in item for item in d.checks)


# ------------------------------------------------------------------- other endings


def test_sigterm_that_was_forwarded_and_not_handled():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).signal(10.0, "SIGTERM").exit(10.01, signal=15).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigterm" and d.confidence == "high"
    assert "whykilled received SIGTERM" in text_of(d)
    assert "the command ended 0.01 s after that" in text_of(d)
    assert "killed by SIGTERM after 10.0 s (exit status 143)" in d.headline
    assert any("who sent the SIGTERM" in item for item in d.unseen)


def test_sigterm_sent_straight_to_the_command():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.0, signal=15).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigterm" and d.confidence == "high"
    assert "no SIGTERM reached whykilled" in text_of(d)
    # A program that cleans up and then lets the signal end it looks the same from outside.
    assert "It had no handler for that signal, or one that let the signal end it" in d.summary


def test_oom_kills_during_a_run_that_sigterm_ended_are_listed():
    # Those of workers, which the command went on without. Then somebody stopped it.
    d = ended(with_a_worker(end=60.0).signal(59.9, "SIGTERM"), 60.2, signal=15)
    assert d.cause == "sigterm" and d.confidence == "high"
    line = "memory.events oom_kill rose by 1 during the run, the last time 40.2 s before the end: "
    line += "the OOM killer killed a process of this cgroup then"
    assert line in d.evidence
    # A second worker goes, and 0.2 s later comes a SIGTERM to the command alone, as `kill` or a
    # supervising program sends it. No sample lies between, but the counters were read then.
    b = with_a_worker(end=60.0).signal(60.3, "SIGTERM", kills=[2, 2]).exit(60.4, signal=15)
    d = classify(b.final(cg=cg(MIB, oom_kill=2, oom=2), host=host(8 * GIB, oom_kill=2)).build())
    assert d.cause == "sigterm"
    assert "rose by 2 during the run, the last time in the 0.30 s before SIGTERM came" in text_of(d)


def test_an_end_by_the_timer_that_whykilled_was_started_with():
    for left, told, meant in ((60.0, True, True), (3600.0, True, False), (None, False, False)):
        b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
        if left is not None:
            b._event(0.0, "timer", left=left)
        steady(b, until=60.0).exit(60.2, signal=14, name="SIGALRM")
        d = classify(b.final(cg=cg(30 * MIB), host=ROOMY).build())
        assert d.cause == "signal" and d.confidence == "high" and d.title == "ended by SIGALRM"
        assert ("whykilled was started with a timer that was to go off" in text_of(d)) is told
        assert ("The program that started whykilled had set that timer" in d.summary) is meant


@pytest.mark.parametrize(
    "signals, line",
    [
        # Ctrl-C did not end it, and then came `kill`.
        ([(8.5, "SIGINT"), (9.9, "SIGTERM")], "the command ended 0.10 s after that SIGTERM"),
        ([(9.0, "SIGTERM"), (9.8, "SIGTERM")], "the command ended 0.20 s after the last SIGTERM"),
        ([(8.5, "SIGINT")], "no SIGTERM reached whykilled before the end: whoever sent it sent it"),
    ],
)
def test_the_sigterm_that_ended_the_command_is_looked_for_by_its_name(signals, line):
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    for at, name in signals:
        b.signal(at, name)
    d = classify(b.exit(10.0, signal=15).final(cg=cg(30 * MIB), host=ROOMY).build())
    assert d.cause == "sigterm" and line in text_of(d)
    for _, name in signals:
        assert f"whykilled received {name} at" in text_of(d)
    if line.startswith("the command"):
        assert "no SIGTERM reached" not in text_of(d)


def exits_with(code, *, signals=(), length=10.0, argv=("sh", "run.sh")):
    b = RecordBuilder(argv=argv).baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=length)
    for t, name in signals:
        b.signal(t, name)
    return b.exit(length, code=code).final(cg=cg(30 * MIB), host=ROOMY)


@pytest.mark.parametrize(
    "code, name, asked, confidence",
    [
        (0, "SIGTERM", 9.7, "high"),  # it saved its state and left
        (143, "SIGTERM", 9.9, "high"),  # the usual code for that
        (1, "SIGINT", 9.9, "high"),
        (130, "SIGTERM", 9.9, "high"),  # with the code for another signal
        (0, "SIGTERM", -40.0, "medium"),
    ],
)
def test_a_command_that_leaves_by_itself_after_a_stop_request_was_stopped(
    code, name, asked, confidence
):
    length = 10.0 if asked > 0 else 100.0
    asked = asked if asked > 0 else length + asked
    d = classify(exits_with(code, signals=[(asked, name)], length=length).build())
    assert d.cause == "stopped" and d.confidence == confidence
    assert d.title == f"stopped on request ({name})"
    gap = round(length - asked, 3)
    assert d.facts["stop_signal"] == name and d.facts["grace"] == gap
    assert (
        f"The job was asked to stop with {name}, and after {fmt_secs(gap)} the command left "
        f"with exit code {code}." in d.summary
    )
    assert ("the usual code for an end by SIGTERM" in d.summary) == (code == 143)
    assert f"whykilled received {name}" in text_of(d)
    assert any("docker events" in item for item in d.checks)


def fails(*lines, signals, code=1, length=60.0, **meta):
    """A command that printed these lines 0.1 s before it left with this exit code."""
    b = exits_with(code, signals=signals, length=length)
    b.meta.update(meta)
    for line in lines:
        b.out(length - 0.1, line, "e")
    return b


TRACEBACK = (
    "Traceback (most recent call last):",
    '  File "serve.py", line 9, in <module>',
    "    answer(table[7])",
)


@pytest.mark.parametrize(
    "name, code, lines, error",
    [
        ("SIGHUP", 1, (*TRACEBACK, "ValueError: bad row in table 7"), "ValueError: bad row in"),
        ("SIGINT", 1, (*TRACEBACK, "KeyError: 7", "", "more"), "KeyError: 7"),
        ("SIGTERM", 1, [f"[rank3]: {line}" for line in (*TRACEBACK, "KeyError: 8")], "KeyError: 8"),
        (
            "SIGTERM",
            1,
            (*TRACEBACK, "OSError: one", "", "During handling of the above exception:", "")
            + (*TRACEBACK, "KeyError: 9"),
            "KeyError: 9",
        ),
        (
            "SIGHUP",
            2,
            ("panic: assignment to entry in nil map", "", "goroutine 1 [running]:"),
            "pan",
        ),
        (
            "SIGHUP",
            101,
            ("thread 'main' panicked at src/main.rs:2:5:", "oh"),
            "thread 'main' panic",
        ),
        (
            "SIGHUP",
            1,
            ('Exception in thread "main" java.lang.RuntimeException: x',),
            "Exception in",
        ),
        # It names a signal, but not the one that came.
        ("SIGHUP", 1, (*TRACEBACK, "RuntimeError: worker got signal: 6"), "RuntimeError: worker"),
    ],
)
def test_an_error_after_a_signal_that_the_program_answered_is_an_error_exit(
    name, code, lines, error
):
    # A server reads its settings again on SIGHUP, works on, and fails later by itself.
    d = classify(fails(*lines, signals=[(53.3, name)], code=code).build())
    assert d.cause == "exit-code" and d.confidence is None
    assert d.title == f"exited with an error 6.70 s after a stop request ({name})"
    assert "Whether the error has to do with it is not recorded" in d.summary
    assert f'the output shows an error after {name}: "{error}' in text_of(d)
    assert f"whykilled received {name}" in text_of(d)
    assert d.facts["stop_signal"] == name and d.facts["grace"] == 6.7


@pytest.mark.parametrize(
    "name, code, lines",
    [
        ("SIGHUP", 129, ("reading the settings",)),  # the code for an end by that signal
        ("SIGINT", 1, (*TRACEBACK, "KeyboardInterrupt")),
        ("SIGTERM", 1, (*TRACEBACK, "SignalException: Process 7 got signal: 15")),
        (
            "SIGTERM",
            1,
            (
                *TRACEBACK,
                "RuntimeError: DataLoader worker (pid 7) is killed by signal: Terminated.",
            ),
        ),
        ("SIGTERM", 3, (*TRACEBACK, "Stopped: SIGTERM")),
        ("SIGTERM", 1, ("panic: child gone: signal: terminated",)),  # the words of Go
        (  # Ctrl-C, and then an error that comes of it
            "SIGINT",
            1,
            (*TRACEBACK, "KeyboardInterrupt", "", "During handling of the above exception:", "")
            + (*TRACEBACK, "RuntimeError: cannot schedule new futures after shutdown"),
        ),
    ],
)
def test_an_end_that_names_the_signal_was_the_stop_however_long_it_took(name, code, lines):
    d = classify(fails(*lines, signals=[(20.0, name)], code=code).build())
    assert d.cause == "stopped" and d.confidence == "high"
    assert d.title == f"stopped on request ({name})" and d.facts["grace"] == 40.0


def reports(b, at, *lines):
    for line in lines:
        b.out(at, line, "e")
    return b


def test_a_job_that_reported_the_signal_went_on_and_failed_later_by_itself():
    # It logged the KeyboardInterrupt of a Ctrl-C and took the next item.
    b = exits_with(1, signals=[(20.0, "SIGINT")], length=60.0)
    reports(b, 20.1, "ERROR: item 7 was interrupted", *TRACEBACK, "KeyboardInterrupt")
    reports(b, 59.9, *TRACEBACK, "ValueError: bad row in table 7")
    d = classify(b.build())
    assert d.cause == "exit-code" and d.confidence is None
    assert d.title == "exited with an error 40.0 s after a stop request (SIGINT)"
    assert 'the output shows an error after SIGINT: "ValueError: bad row' in text_of(d)
    assert "names the signal" not in text_of(d)


def test_an_error_that_names_the_signal_long_before_the_end_proves_little():
    b = exits_with(1, signals=[(20.0, "SIGINT")], length=60.0)
    reports(b, 20.1, *TRACEBACK, "KeyboardInterrupt")
    d = classify(b.build())
    assert d.cause == "stopped" and d.confidence == "medium"
    assert "An error in its output names the signal, 39.9 s before the end" in d.summary
    assert "one can also report it and go on" in d.summary
    # A second Ctrl-C just before the end did it, whatever came of the first.
    b = exits_with(1, signals=[(20.0, "SIGINT"), (59.5, "SIGINT")], length=60.0)
    reports(b, 20.1, *TRACEBACK, "KeyboardInterrupt")
    d = classify(b.build())
    assert d.cause == "stopped" and d.confidence == "high"


def test_an_error_that_is_not_recognised_after_a_signal_with_two_uses():
    # A shell script that reads its settings again on SIGHUP. Much later `cp` fails and ends it.
    b = exits_with(1, signals=[(53.3, "SIGHUP")], length=60.0)
    b.out(53.4, "settings reloaded", "o").out(59.9, "cp: table7.csv: No such file or directory")
    d = classify(b.build())
    assert d.cause == "exit-code" and d.confidence is None
    assert d.title == "exited with an error 6.70 s after a stop request (SIGHUP)"
    assert "Whether the error has to do with it is not recorded" in d.summary
    # With exit code 0, or at once, the request is the likely reason, and the doubt is told.
    for name, use in (("SIGHUP", "reading their settings again"), ("SIGQUIT", "printing their")):
        for asked, code in ((53.3, 0), (59.5, 1)):
            d = classify(exits_with(code, signals=[(asked, name)], length=60.0).build())
            assert d.cause == "stopped" and d.confidence == "medium"
            assert f"Some programs take {name} for something else, such as {use}" in d.summary


@pytest.mark.parametrize("code, name", [(143, "SIGTERM"), (130, "SIGINT")])
def test_a_code_for_another_signal_than_the_one_that_came(code, name):
    # A shell went on after SIGHUP, and then `kill` ended what it waited for.
    b = exits_with(code, signals=[(50.0, "SIGHUP")], length=60.0)
    d = classify(b.build())
    assert d.title == f"exit code {code}, which stands for {name}" and d.confidence == "medium"
    assert "whykilled received SIGHUP at" in text_of(d) and "Nothing killed it" not in d.summary
    # So soon after a request it is the way that the command left.
    b = exits_with(code, signals=[(59.5, "SIGHUP")], length=60.0)
    assert classify(b.build()).title == "stopped on request (SIGHUP)"


def test_the_length_of_a_run_is_that_of_the_command():
    # On a machine with far too much to do whykilled needed 34 s for its own start.
    b = RecordBuilder(started=RecordBuilder.START - 34.2).baseline(cg=cg(20 * MIB), host=ROOMY)
    d = classify(steady(b).exit(10.0, code=3).final().build())
    assert d.headline == "`python train.py` exited with code 3 after 10.0 s"
    assert (d.facts["started"], d.facts["duration"]) == (RecordBuilder.START, 10.0)
    b.events = [ev for ev in b.events if ev["k"] != "spawn"]  # a record with a damaged line
    assert classify(b.build()).facts["duration"] == 44.2


def test_a_request_that_did_not_reach_the_command_is_not_why_it_left():
    # `sudo` runs as root: whykilled may not send it a signal.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).signal(9.0, "SIGTERM", to="failed").exit(10.0, code=3)
    d = classify(b.final(cg=cg(30 * MIB), host=ROOMY).build())
    assert d.cause == "exit-code" and d.title == TITLES["exit-code"]
    assert "whykilled received SIGTERM" in text_of(d) and "could not forward it" in text_of(d)


def test_nothing_is_certain_about_a_later_exit_that_shows_no_reason():
    for name, asked, code in (
        ("SIGTERM", 52.0, 0),
        ("SIGTERM", 52.0, 3),
        ("SIGHUP", 59.5, 0),
        ("SIGHUP", 59.5, 1),
    ):
        d = classify(fails("working", signals=[(asked, name)], code=code).build())
        assert d.cause == "stopped" and d.confidence == "medium", (name, asked, code)
        assert "is likely, but nothing in the record shows it" in d.summary
    # An error this soon after SIGTERM: a worker process that got it too is gone, for example.
    lines = (*TRACEBACK, "BrokenPipeError: [Errno 32] Broken pipe")
    d = classify(fails(*lines, signals=[(59.6, "SIGTERM")]).build())
    assert d.cause == "stopped" and d.confidence == "medium"
    assert "an error so soon after the request" in d.summary and "BrokenPipeError" in text_of(d)
    # With --no-capture an error is not in the record, and exit code 1 is what Python gives.
    unseen = {"stdout": "inherit", "stderr": "inherit"}
    d = classify(fails(signals=[(52.0, "SIGTERM")], capture=unseen).build())
    assert d.cause == "stopped" and d.confidence == "low"
    assert "The output was not recorded, so an error of its own may have ended it" in d.summary
    d = classify(fails(signals=[(52.0, "SIGTERM")], capture=unseen, code=0).build())
    assert d.confidence == "medium"


def test_an_error_before_the_stop_request_does_not_count():
    b = fails("leaving", signals=[(52.0, "SIGTERM")], code=3)
    for line in (*TRACEBACK, "ValueError: logged, and dealt with"):
        b.out(30.0, line, "o")
    d = classify(b.build())
    assert d.cause == "stopped" and d.confidence == "medium"
    assert "logged, and dealt with" not in text_of(d)


def test_the_signal_that_came_last_is_the_request():
    # Read the settings again, then stop.
    d = classify(fails(signals=[(20.0, "SIGHUP"), (59.0, "SIGTERM")], code=0).build())
    assert d.title == "stopped on request (SIGTERM)" and d.confidence == "high"
    assert d.facts["stop_signal"] == "SIGTERM" and d.facts["grace"] == 1.0
    # systemd can send both at once, and SIGTERM is the one that surely asks for a stop.
    d = classify(fails(signals=[(59.0, "SIGTERM"), (59.0, "SIGHUP")], code=0).build())
    assert d.title == "stopped on request (SIGTERM)" and d.confidence == "high"
    # The second Ctrl-C did it. The time is the one since the first.
    d = classify(fails(signals=[(20.0, "SIGINT"), (59.0, "SIGINT")], code=0).build())
    assert d.confidence == "high" and d.facts["grace"] == 40.0


def test_a_crash_after_a_stop_request_stays_a_crash():
    for end in ({"signal": 11}, {"code": 139}):
        b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
        steady(b).signal(9.7, "SIGTERM").exit(10.0, **end).final(cg=cg(30 * MIB), host=ROOMY)
        d = classify(b.build())
        assert d.cause == "crash", end
        assert "whykilled received SIGTERM" in text_of(d)


def test_a_stop_request_long_before_an_ordinary_exit_is_only_listed():
    d = classify(exits_with(0, signals=[(10.0, "SIGINT")], length=200.0).build())
    assert d.cause == "ok" and "whykilled received SIGINT" in text_of(d)
    d = classify(exits_with(3, signals=[(10.0, "SIGINT")], length=200.0).build())
    assert d.cause == "exit-code" and "whykilled received SIGINT" in text_of(d)


def test_a_worker_that_the_output_says_was_killed_comes_before_a_stop_request():
    b = job_with_an_oom_kill(596.0, 600.0, WORKER_LOST, code=1)
    b.signal(599.0, "SIGTERM")
    d = classify(b.build())
    assert d.cause == "oom-cgroup"
    # Without such a message the stop request explains the exit, and the kill is evidence.
    b = job_with_an_oom_kill(596.0, 600.0, "shutting down", code=1)
    b.signal(599.0, "SIGTERM")
    d = classify(b.build())
    assert d.cause == "stopped"
    assert "the OOM killer killed a process of this cgroup then" in text_of(d)


def test_an_exit_code_that_stands_for_a_signal_is_not_proof_of_one():
    d = classify(exits_with(143).build())
    assert d.cause == "sigterm" and d.confidence == "medium"
    assert d.title == "exit code 143, which stands for SIGTERM"
    assert (
        "exit code 143 is 128 + 15: a shell reports this way that SIGTERM ended a process it "
        "waited for, and a program that handles SIGTERM may leave with it too" in text_of(d)
    )
    d = classify(exits_with(130).build())
    assert d.cause == "signal" and d.confidence == "medium"
    assert d.title == "exit code 130, which stands for SIGINT"
    assert "The command left with the code for an end by SIGINT" in d.summary


def test_the_exit_code_of_a_crash_is_certain_only_with_a_second_sign():
    b = exits_with(139)
    d = classify(b.build())
    assert d.cause == "crash" and d.confidence == "medium"
    b.faults[200] = "Fatal Python error: Segmentation fault"
    assert classify(b.build()).confidence == "high"


def test_exit_code_129_is_an_ordinary_error_unless_there_was_a_hangup():
    # `git diff --no-such-option` exits with 129.
    d = classify(exits_with(129, argv=("git", "diff", "--oops")).build())
    assert d.cause == "exit-code" and d.confidence is None
    assert "no SIGHUP reached whykilled before the end, and some programs, such as" in text_of(d)
    d = classify(exits_with(129, signals=[(9.8, "SIGHUP")]).build())
    assert d.cause == "stopped" and d.facts["stop_signal"] == "SIGHUP"
    # One that came long before is no stop request any more, but the record has it.
    d = classify(exits_with(129, signals=[(10.0, "SIGHUP")], length=210.0).build())
    assert d.cause == "signal" and d.title == "exit code 129, which stands for SIGHUP"
    assert d.confidence == "medium" and "whykilled received SIGHUP at" in text_of(d)
    assert "no SIGHUP" not in text_of(d)


def test_segfault_is_a_crash_and_points_at_the_faulthandler_stack():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.0, signal=11).final(cg=cg(30 * MIB), host=ROOMY)
    b.faults[100] = "Fatal Python error: Segmentation fault"
    d = classify(b.build())
    assert d.cause == "crash" and d.title == "crash in native code (SIGSEGV)"
    assert "faulthandler wrote the Python stack" in text_of(d)
    assert "The fault is in native code" in d.summary
    assert d.checks == ["The Python stack at the crash shows which call entered the native code."]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_a_crash_without_a_python_stack_does_not_send_anyone_to_it(platform):
    def crashed(**meta) -> RecordBuilder:
        b = RecordBuilder(platform=platform, argv=("./solver",), **meta).baseline(host=ROOMY)
        return b.exit(10.0, signal=11).final(host=ROOMY)

    d = classify(crashed().build())
    assert d.cause == "crash" and "Python stack" not in " ".join(d.checks)
    assert "in native code: the program itself or a library." in d.summary
    assert "a debugger such as gdb or lldb" in d.checks[0]
    assert ("DiagnosticReports" in d.checks[0]) == (platform == "darwin")
    b = crashed(faulthandler=False)
    b.py[100] = PyRecord(pid=100, started=b.START, samples=[StackSample(b.START + 9.9, {})])
    d = classify(b.build())
    assert "an extension module, a library or the interpreter, or another program" in d.summary
    assert "Without `--no-faulthandler` the report has the Python stack" in d.checks[1]


def crash_that_nothing_noted(
    last=29.9, pid=100, code=None, signum=11, core=False, output=None, platform="linux", **py
) -> Diagnosis:
    return classify(native_crash(last, pid, code, signum, core, output, platform, **py).build())


def native_crash(last, pid, code, signum, core, output, platform, **py) -> RecordBuilder:
    """A process of 1 GiB crashed after 30 s, and faulthandler wrote nothing about that. The hook
    took the last stack of process `pid` after `last` seconds, or none when that is None."""
    b = RecordBuilder(platform=platform, faulthandler=True).baseline(host=ROOMY)
    b.sample(29.5, mem=GIB, host=ROOMY)
    b.sample(29.95, mem=MIB, host=ROOMY)  # the kernel has taken most of its memory back
    if output:
        b.out(29.9, output, stream="e")
    if code is None:
        b.exit(30.0, signal=signum, core=core)
    else:
        b.exit(30.0, code=code)
    b.watched = {pid}
    if last is not None:
        b.py[pid] = PyRecord(pid=pid, started=b.START - 5, **{"interval": 0.1, **py})
        b.py[pid].samples = [StackSample(b.START + last, {1: [Frame("job.py", 1, "f")]})]
    return b.final(host=ROOMY)


def tells_of_the_stack(d: Diagnosis) -> bool:
    assert d.cause == "crash"
    found = ["used up its stack" in d.summary, "no Python stack of the crash" in text_of(d)]
    found.append("very deep recursion" in " ".join(d.checks))
    assert len(set(found)) == 1
    return found[0]


@pytest.mark.parametrize("core", [False, True])
def test_a_crash_that_faulthandler_could_not_note_may_be_for_lack_of_stack(core):
    # The last stack can be old: the kernel had a core dump to write, or a native call held the
    # interpreter lock before it used up the stack. None: there is no sampler.
    for last in (29.9, 0.0, -1000.0, None):
        d = crash_that_nothing_noted(last=last, core=core)
        assert tells_of_the_stack(d)
        assert "If it was still Python, it may have used up its stack" in d.summary
        first = 0 if last in (29.9, None) else 1  # with an old one it may be another program
        assert "very deep recursion" in d.checks[first] and "debugger" in d.checks[1 - first]
    ended = RecordBuilder.START + 29.95
    for other in (
        {"pid": 200},  # the command itself is no Python program
        {"exit_t": ended},  # after its end faulthandler is off
        {"signum": 6},
        {"platform": "darwin"},
        {"output": "Fatal Python error: Segmentation fault"},  # it was set by the program
    ):
        assert not tells_of_the_stack(crash_that_nothing_noted(core=core, **other)), other


def test_a_report_says_no_more_about_the_place_of_a_crash_than_the_record_shows():
    python = "in native code: an extension module, a library or the interpreter"
    perhaps = python + ", or another program if os.exec() had put one in its place."
    ended = RecordBuilder.START + 29.95
    for record, place in (
        ({}, perhaps),  # os.exec() leaves no note, and the new program can crash at once
        ({"last": 0.0}, perhaps),
        ({"last": None}, perhaps),
        ({"exit_t": ended}, python + "."),  # it crashed as the interpreter shut down
        ({"output": "Fatal Python error: Segmentation fault"}, python + "."),
        ({"pid": 200}, "in native code: the program itself or a library."),
        # It was a child of this process, and that can have been any program.
        ({"code": 139}, "in native code: the program itself or a library."),
        ({"code": 139, "exit_t": ended}, "in native code: the program itself or a library."),
        ({"code": 139, "output": "Fatal Python error: Aborted"}, python + "."),
    ):
        assert place in crash_that_nothing_noted(**record).summary, record


def test_the_advice_goes_by_whether_there_is_a_core_dump():
    # On Linux the kernel says that there was one also when the program that got it has thrown it
    # away. Ubuntu's apport does that with `ulimit -c 0`, for a program that is in no package.
    advice, made = "let it leave a core dump", "The kernel made a core dump of the crash."
    for platform, words in (
        ("linux", [made, "/proc/sys/kernel/core_pattern", "keeps none", "`ulimit -c unlimited`"]),
        ("darwin", ["The crash left a core dump.", "/cores"]),
    ):
        without, (first, *_) = (
            crash_that_nothing_noted(signum=6, core=core, platform=platform).checks
            for core in (False, True)
        )
        assert advice in without[0] and words[1] not in without[0]
        assert advice not in first and all(word in first for word in words)


@pytest.mark.parametrize(
    "message, name, says",
    [
        ("warning: Cannot allocate memory, no cache", "SIGSEGV", "allocation failed"),
        ("FATAL ERROR: JavaScript heap out of memory", "SIGABRT", "heap was full"),
        (SHM_LINE, "SIGBUS", "shared memory"),
    ],
)
def test_a_message_from_before_a_long_core_dump_is_no_sure_sign(message, name, says):
    # The program may have got over it, and have crashed for another reason much later.
    def crash(before: float, core: bool) -> Diagnosis:
        b = RecordBuilder(argv=("./solver",)).baseline(host=ROOMY)
        for t in range(10, 600, 10):
            b.sample(float(t), mem=GIB, host=ROOMY, shm=[63 * MIB, 64 * MIB])
        b.out(600.0 - before, message, stream="e")
        b.exit(600.0, signal={"SIGSEGV": 11, "SIGABRT": 6, "SIGBUS": 7}[name], name=name, core=core)
        return classify(b.final(host=ROOMY).build())

    for core in (False, True):
        d = crash(20.0, core)
        assert d.confidence == "high" and says in d.title
        assert ("just before the end" in d.summary) == (name != "SIGBUS")
        assert "crashed for another reason" not in d.summary
        assert ("did not go on without it" in d.summary) == ("allocation" in says)
    d = crash(85.0, True)
    assert "did not go on without it" not in d.summary
    assert ("crashed for another reason" in d.summary) == ("allocation" in says)
    assert d.confidence == "medium" and says in d.title
    dump = "(the kernel can have been writing the core dump since then)"
    assert (f"1 min 25 s before the end {dump}" in d.summary) == (name != "SIGBUS")
    if name != "SIGBUS":  # that /dev/shm was full shows in the samples as well
        d = crash(85.0, False)
        assert "crash in native code" in d.title and "before the end" not in d.summary


@pytest.mark.parametrize("last", [29.9, 9.0, None])
@pytest.mark.parametrize("code, pid", [(None, 100), (139, 200)])
def test_a_python_stack_of_the_crash_shows_that_python_was_there(last, code, pid):
    # However old the last sample is: the kernel had a core dump to write, native code held the
    # interpreter lock for a while, or there was no sampler.
    b = native_crash(last, pid, code, 11, True, None, "linux")
    b.faults[pid] = "Fatal Python error: Segmentation fault"
    d = classify(b.build())
    assert "faulthandler wrote the Python stack at the crash" in text_of(d)
    assert "in native code: an extension module, a library or the interpreter." in d.summary
    assert not tells_of_the_stack(d)


def test_the_python_stack_of_another_crash_is_not_taken_for_that_of_the_command():
    b = native_crash(29.9, 100, None, 11, False, None, "linux")
    b.faults[200] = "Fatal Python error: Aborted"  # a worker, and the job went on
    d = classify(b.build())
    assert "wrote the Python stack of another process that crashed (shown below)" in text_of(d)
    assert "stack at the crash" not in " ".join([*d.evidence, *d.checks]) and tells_of_the_stack(d)
    # `timeout` is no Python process. It ends by the signal that ended the job.
    b = native_crash(29.9, 200, None, 11, False, None, "linux")
    b.faults[200] = "Fatal Python error: Segmentation fault"
    d = classify(b.build())
    assert "faulthandler wrote the Python stack at the crash (shown below)" in text_of(d)
    assert "in native code: an extension module, a library or the interpreter." in d.summary


def test_a_crash_in_a_child_may_have_been_in_a_python_process():
    for last in (29.9, -45.0):  # sh does not say whether its child left a core dump
        d = crash_that_nothing_noted(code=139, pid=200, last=last)
        assert tells_of_the_stack(d) and "If it was a Python process, it may have" in d.summary
        assert "debugger" in d.checks[0] and "very deep recursion" in d.checks[1]
    ended = RecordBuilder.START + 29.95
    for other in (
        {"last": -60.0},  # a forked worker that ended by os._exit(), say
        {"last": None},  # without the sampler nothing shows how long it was there
        {"exit_t": ended},
    ):
        d = crash_that_nothing_noted(code=139, pid=200, **other)
        assert not tells_of_the_stack(d), other


def test_interrupt_from_the_terminal():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).signal(9.9, "SIGINT", scope="group", to="nobody", tty=True)
    b.exit(10.0, signal=2).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "signal" and d.title == "ended by SIGINT"
    assert "usually Ctrl-C" in text_of(d)


def test_plain_error_exit_with_a_hint_from_the_output():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b.out(9.9, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB.")
    b.exit(10.0, code=1).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "exit-code" and d.confidence is None
    assert "Nothing killed it" in d.summary
    assert "CUDA out of memory: the GPU ran out" in text_of(d)
    assert "exited with code 1 after 10.0 s" in d.headline


def test_clean_exit():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.0, code=0).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "ok" and d.evidence == [] and d.unseen == []


def test_an_ordinary_error_names_what_would_not_be_in_the_record():
    # `kill PID` to a program that handles SIGTERM and leaves with code 1, for one.
    d = classify(exits_with(1).build())
    assert d.cause == "exit-code"
    assert any("sent straight to the command that it caught" in item for item in d.unseen)


def own_start() -> int:
    started = process_start(os.getpid())
    if started is None:
        pytest.skip("the start of a process cannot be read here")
    return started


@pytest.mark.parametrize("clock", [0.0, 7200.0, -7200.0])
def test_a_run_whose_supervisor_is_alive_is_still_running(clock):
    # The clock of a virtual machine can be set while the run goes on, as after a pause. The
    # times in the record then say nothing about when whykilled itself started.
    b = RecordBuilder(supervisor_pid=os.getpid(), supervisor_start=own_start(), **pid_space())
    b.START = time.time() - 5.0 - clock
    b.meta["started"] = b.START
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=5.0)
    d = classify(b.build())
    assert d.cause == "running"
    assert "is still running" in d.headline


def test_a_later_process_with_the_pid_of_the_supervisor_is_not_taken_for_it():
    b = RecordBuilder(supervisor_pid=os.getpid(), supervisor_start=own_start() - 1, **pid_space())
    b.START = time.time() - 5.0
    b.meta["started"] = b.START
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    assert classify(steady(b, until=5.0).build()).cause == "vanished"


def test_a_run_goes_on_by_its_last_entry_where_no_start_can_be_read():
    b = RecordBuilder(supervisor_pid=os.getpid(), supervisor_start=None, **pid_space())
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    rec = steady(b).build()
    assert classify(rec, now=b.START + 20.0).cause == "running"
    assert classify(rec, now=b.START + 50.0).cause == "vanished"


ELSEWHERE = {
    "another container": ({"pid_ns": "pid:[4026539999]"}, 5.0),
    "another machine": ({"host": "node-17", "boot_id": "0f1e"}, 90.0),
}


@pytest.mark.parametrize("place", ELSEWHERE)
def test_a_run_that_still_writes_elsewhere_has_not_been_killed(place):
    # On the login node of a cluster, say: the job runs on another machine and the folder
    # is shared. Its processes cannot be looked up, only whether the record still grows.
    there, silence = ELSEWHERE[place]
    b = RecordBuilder(supervisor_pid=os.getpid(), **{**pid_space(), **there})
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    rec = steady(b).build()
    d = classify(rec, now=b.START + 10.4)
    assert d.cause == "running" and d.confidence is None
    assert d.title == "still running, as far as the record shows"
    assert "was still running 0.40 s ago" in d.headline
    assert "cannot be looked up from here" in d.summary
    assert f"after {fmt_secs(silence)} without a new entry it counts as over" in d.summary
    assert d.facts["place"] == place and d.facts["last_entry_age"] == 0.4
    assert not any("whykilled was not running then" in item for item in d.unseen)
    if place == "another machine":
        assert "(node-17)" in d.summary and d.settles_in is None
    else:
        assert d.settles_in == pytest.approx(silence - 0.4)
    assert classify(rec, now=b.START + 9.0).cause == "running"  # the clock there is ahead
    late = classify(rec, now=b.START + 10.0 + silence + 0.1)
    assert late.cause == "vanished" and "place" not in late.facts
    # whykilled stopped writing and a Python process of the job did not: whykilled is gone.
    b.py[555] = stack_samples(555, [1.0, 9.9, 10.0 + silence + 5.0], ppid=b.child_pid)
    d = classify(b.build(), now=b.START + 10.0 + silence + 5.1)
    assert d.cause == "supervisor-gone" and "the job ran on" in d.summary


def test_an_unfinished_run_of_a_machine_with_this_name_may_be_from_before_a_restart():
    b = RecordBuilder(supervisor_pid=os.getpid(), **{**pid_space(), "boot_id": "0f1e"})
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    d = classify(steady(b).build(), now=b.START + 20.0)
    assert d.cause == "running"
    assert "another machine of the same name, or on this one before it was restarted" in d.summary


def test_a_long_interval_allows_for_a_longer_silence():
    b = RecordBuilder(interval=30.0, **{**pid_space(), "pid_ns": "pid:[4026539999]"})
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    rec = steady(b).build()
    assert classify(rec, now=b.START + 280.0).cause == "running"
    assert classify(rec, now=b.START + 320.0).cause == "vanished"


def test_an_empty_record():
    d = classify(Record(path="/nowhere"))
    assert d.cause == "unknown" and "no readable record" in d.headline


# ------------------------------------------------------------------------ evidence lines


def test_gpu_memory_is_quoted_when_it_was_sampled():
    b = RecordBuilder(gpu_tool="/usr/bin/nvidia-smi").baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, 21):
        b.sample(i * 0.5, mem=70 * MIB, cg=cg(80 * MIB), host=ROOMY, gpu=[[0, 23900, 24564, 99]])
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert "GPU 0 had 23900 of 24564 MiB in use" in text_of(d)
    assert not any("nvidia-smi" in item for item in d.unseen)


def test_memory_growth_is_described_only_when_it_is_real():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, 41):
        b.sample(i * 0.5, mem=100 * MIB + i * 20 * MIB, cg=cg(120 * MIB, None), host=ROOMY)
    b.exit(20.2, signal=9).final(cg=cg(30 * MIB, None), host=ROOMY)
    line = next(item for item in classify(b.build()).evidence if "process tree RSS" in item)
    assert line == (
        "process tree RSS was 900.0 MiB at the last sample, 0.20 s before the end; "
        "it grew from 500.0 MiB in the 10.0 s before that (40.0 MiB/s)"
    )

    flat = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(flat).exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    line = next(item for item in classify(flat.build()).evidence if "process tree RSS" in item)
    assert line == "process tree RSS was 72.0 MiB at the last sample, 0.20 s before the end"


def test_no_capture_and_missing_gpu_are_listed_as_not_observable():
    b = RecordBuilder(capture={"stdout": "inherit", "stderr": "inherit"})
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b).exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    unseen = "\n".join(classify(b.build()).unseen)
    assert "it ran with --no-capture" in unseen
    assert "nvidia-smi was not found" in unseen
    assert "/dev/kmsg could not be read (Permission denied)" in unseen
    assert "signals sent straight to the command" in unseen


# ------------------------------------------- a small job killed while memory ran short

SHORT = host(300 * MIB, psi=40.0)  # 2% of 16 GiB available, and tasks stalled on memory


def test_a_small_job_killed_while_the_host_was_short_is_an_external_kill():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, usage=60 * MIB, limit=None, host_reading=SHORT)
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None), host=SHORT)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "medium"
    assert d.title == "SIGKILL sent by a process"
    held, used = d.facts["job_memory"], d.facts["host_used"]
    assert held < 0.01 * used
    assert f"this job held only {fmt_bytes(held)} of the {fmt_bytes(used)} in use" in d.summary
    assert "The kernel's OOM killer did not act" in d.summary
    assert "at the last sample host MemAvailable was down to 2% of RAM" in text_of(d)
    assert f"the job's processes held {fmt_bytes(held)}" in text_of(d)
    assert any("systemd-oomd" in item for item in d.checks)  # still worth a look
    wrapped = RecordBuilder(argv=("sh", "-c", "python train.py")).baseline(
        cg=cg(20 * MIB, None), host=ROOMY
    )
    steady(wrapped, usage=60 * MIB, limit=None, host_reading=SHORT)
    wrapped.exit(10.2, code=137).final(cg=cg(6 * MIB, None), host=SHORT)
    assert classify(wrapped.build()).confidence == "low"


@pytest.mark.parametrize(
    "usage, reading, cause",
    [
        (60 * MIB, SHORT, "sigkill"),
        (12 * GIB, SHORT, "pressure-kill"),
        (15 * MIB, SWAP_FULL, "sigkill"),
    ],
)
@pytest.mark.parametrize("own", [True, False])
def test_the_oom_killer_that_killed_another_process_is_not_said_to_have_done_nothing(
    usage, reading, cause, own
):
    def run(*kills, limit=None, swap=0):
        """The job is killed at 60 s. kills: (when, by which counter) of the OOM kills."""

        def seen(at):
            job = sum(when <= at and which == "job" for when, which in kills)
            events = {"oom_kill": job} if own else None
            host_count = sum(when <= at for when, _ in kills)
            row = cg(usage, limit, swap=swap, **({"oom_kill": job} if events else {}))
            if not own:
                row.pop("ev")
            return {"cg": row, "host": {**reading, "oom_kill": host_count}}

        b = RecordBuilder().baseline(**seen(0))
        for i in range(1, 120):
            b.sample(i * 0.5, mem=usage, **seen(i * 0.5))
        return classify(b.exit(60.0, signal=9).final(**seen(61)).build())

    d = run()
    assert d.cause == cause and "OOM killer did not act" in d.summary
    d = run((10.0, "host"))
    assert d.cause == cause and "did not act" not in d.summary
    did = "killed no process of this job's cgroup" if own else "killed nothing at the end"
    assert f"OOM killer {did}" in d.summary
    if own:  # long before the end, and the job went on
        d = run((10.0, "job"))
        assert d.cause == cause and "did not act" not in d.summary
        assert "OOM killer killed no process of this job's cgroup at the end" in d.summary


def test_a_job_that_held_most_of_the_memory_in_use_is_a_pressure_kill():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, usage=12 * GIB, limit=None, host_reading=SHORT)
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None), host=SHORT)
    d = classify(b.build())
    assert d.cause == "pressure-kill" and d.confidence == "medium"
    assert "the job's processes held" not in text_of(d)


def test_a_job_with_more_processes_than_were_counted_is_not_called_small():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, usage=60 * MIB, limit=None, host_reading=SHORT)
    for row in b.samples:
        row.update(n=1024, more=True)
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None), host=SHORT)
    d = classify(b.build())
    assert d.cause == "pressure-kill"  # its share of the memory in use is not known
    assert re.search(
        r"process tree RSS was .*, in 1024 of its processes: there were more", text_of(d)
    )
    assert "the job's processes held" not in text_of(d)


def test_a_job_stalled_inside_a_limit_of_its_own_is_not_called_small():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, usage=150 * MIB, psi=55.0)  # under its 256 MiB limit, but stalling on memory
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "pressure-kill"
    assert "tasks of the cgroup were stalled on memory 55% of the time" in text_of(d)


def test_cgroup_stalls_without_a_limit_follow_the_share_rule():
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    steady(b, usage=60 * MIB, limit=None, psi=55.0)  # no limit: the stalls are the host's
    b.exit(10.2, signal=9).final(cg=cg(6 * MIB, None), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill"
    assert "tasks of the cgroup were stalled on memory 55% of the time" in text_of(d)


def test_a_small_job_on_macos_under_critical_pressure_is_an_external_kill():
    critical = {"total": 16 * GIB, "pressure": 4, "free_pct": 3}
    b = RecordBuilder(platform="darwin").baseline(host={"total": 16 * GIB, "pressure": 1})
    for i in range(1, 11):
        b.sample(i * 0.5, mem=40 * MIB, host=critical)
    b.exit(5.2, signal=9).final(host=critical)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "low"
    assert "macOS reported critical memory pressure" in text_of(d)
    assert f"this job held only {fmt_bytes(40 * MIB)}" in d.summary


# ---------------------------------------------------------------- how long a grace is


def test_a_long_wait_between_stop_and_kill_lowers_the_confidence():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=310.0)
    b.signal(10.0, "SIGTERM").exit(310.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "term-then-kill" and d.confidence == "medium"


def test_a_stop_request_long_before_the_kill_is_not_its_first_step():
    # A SIGHUP from a closed terminal, half an hour before an unrelated kill -9.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=1810.0)
    b.signal(10.0, "SIGHUP").exit(1810.0, signal=9).final(cg=cg(30 * MIB), host=ROOMY)
    d = classify(b.build())
    assert d.cause == "sigkill" and d.confidence == "high"
    assert "whykilled received SIGHUP 30 min 0 s before the end" in text_of(d)
    assert "no stop request reached whykilled in the 15 min 0 s before the kill" in text_of(d)


def ends_long_after(requests, how, end=1810.0):
    """One record for each way in which a report says that nothing asked the job to stop."""
    killed = how.startswith("killed")
    mac, last, meta = None, ROOMY, {}
    if how.endswith("on macOS"):
        mac = last = {"total": 16 * GIB, "pressure": 2 if "warning" in how else 1, "free_pct": 30}
    elif how.endswith("with full swap"):
        last = SWAP_FULL
    elif how.endswith("short of memory"):
        last = host(4 * GIB, psi=71.0)
    if how.endswith("nobody knows about the command"):
        meta = {"pdeathsig": False}
    b = RecordBuilder(platform="darwin" if mac else "linux", **meta)
    b.baseline(cg=None if mac else cg(20 * MIB, None, swap=0), host=last)
    for t in (end - 1.0, end - 0.5, end):
        usage = None if mac else cg(15 * MIB, None, swap=0)
        b.sample(t, mem=10 * MIB, cg=usage, host=last)
    for request in requests:
        b.signal(*request[:2], to=request[2])
    if killed:
        b.exit(end, signal=9).final(cg=None if mac else cg(15 * MIB, None, swap=0), host=last)
    return classify(b.build())


DENIALS = re.compile(
    r"no stop request (?:came |reached whykilled )?(?:before|first)|recorded no signal|no warning"
    r"|passed no stop request"
)


@pytest.mark.parametrize("which", ["killed", "everything was gone"])
@pytest.mark.parametrize(
    "where",
    [
        "",
        "on macOS",
        "at the warning level on macOS",
        "with full swap",
        "and the host was short of memory",
        "and nobody knows about the command",
    ],
)
def test_no_report_denies_a_stop_request_that_the_record_holds(which, where):
    how = f"{which} {where}".strip()
    for requests in (
        [],
        [(10.0, "SIGTERM", "command")],
        [(1800.0, "SIGTERM", "failed")],
        [(890.0, "SIGTERM", "command"), (930.0, "SIGTERM", "command")],
    ):
        d = ends_long_after(requests, how)
        text = " ".join([d.title, text_of(d)])
        told = DENIALS.findall(text)
        if not requests:
            assert told, text  # this is one of the reports that say so
        elif requests[0][0] == 10.0:  # half an hour before the end: not the first step of the kill
            assert d.cause != "term-then-kill" and not told, text
            assert "in the 15 min 0 s before" in text and "SIGTERM 30 min 0 s before" in text
        elif requests[0][0] == 890.0:  # it began 15 min 20 s before the end, and went on later
            assert d.cause == "term-then-kill" and not told, text
            assert "in the 15 min 0 s before" not in text and d.facts["grace"] == 920.0
        else:  # whykilled could not pass it on, but somebody has asked for a stop
            assert d.cause == "term-then-kill" and not told, text
            assert "and could not forward it" in text and d.facts["grace"] == 10.0


# ------------------------------------------------------------------------ a full disk


def test_a_full_disk_is_evidence():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b, until=6.0).exit(10.0, code=1)
    b.final(cg=cg(30 * MIB), host=ROOMY, full=[b.START + 6.5, b.START + 10.0])
    d = classify(b.build())
    start, end = fmt_clock(b.START + 6.5), fmt_clock(b.START + 10.0)
    assert (
        f"the disk with the record had no room for samples from {start} to {end}, the" in text_of(d)
    )
    assert d.cause == "exit-code"
    b.events[-2]["full"] = [b.START + 6.5, b.START + 6.5]
    assert f"had no room for samples at {start}, the last time that it" in text_of(
        classify(b.build())
    )


def test_a_record_that_a_full_disk_cut_short_proves_less():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    assert classify(b.build()).confidence == "medium"
    b.cut = True
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert "the last line that whykilled wrote is cut short, which a full disk does" in text_of(d)
    b.signal(9.0, "SIGTERM")
    assert classify(b.build()).cause == "term-then-kill" and classify(b.build()).confidence == "low"


def test_whykilled_may_have_been_alive_when_it_had_no_room_to_write():
    # Short lines of the sampler still fitted into the last block of its file.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b.py[555] = stack_samples(555, [1.0, 9.9, 18.0], ppid=b.child_pid)
    assert classify(b.build()).cause == "supervisor-gone"
    b.cut = True
    assert classify(b.build()).cause == "vanished"


# ------------------------------------------------- whykilled stopped, the job went on

CALM_MAC = {"total": 16 * GIB, "pressure": 1, "free_pct": 61}


def mac_run(until=5.0):
    b = RecordBuilder(platform="darwin").baseline(host=CALM_MAC)
    for i in range(1, int(until / 0.5) + 1):
        b.sample(i * 0.5, mem=40 * MIB, host=CALM_MAC)
    return b


def test_stack_samples_after_whykilled_stopped_show_that_the_job_ran_on():
    b = mac_run()
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9, 12.0, 95.0])
    d = classify(b.build())
    assert d.cause == "supervisor-gone" and d.confidence == "high"
    assert "stood still" not in d.summary
    # For a shorter time, whykilled may have been there and have had no CPU time.
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9, 12.0, 20.0])
    d = classify(b.build())
    assert d.cause == "supervisor-gone" and d.confidence == "medium"
    assert "whykilled only stood still in that time" in d.summary
    assert "A stop request that came in between would then be missing" in d.summary
    assert d.title == TITLES["supervisor-gone"]
    assert "the job ran on" in d.summary and "15.0 s more" in d.summary
    assert f"pid {b.child_pid}, a Python process of the job, wrote stack samples" in text_of(d)
    assert d.facts["still_running"] is None
    assert any("not killed with whykilled" in item for item in d.checks)
    assert any("how the job ended" in item for item in d.unseen)


def test_stack_samples_that_end_with_whykilled_are_no_sign_of_it():
    for last, exit_t, line in (
        (5.1, None, "the last stack sample of the job's Python processes came 0.10 s after whyk"),
        (4.95, None, "no Python process of the job wrote a stack sample after whykilled's last en"),
        (4.9, 5.5, "a Python process of the job exited 0.50 s after whykilled's last entry"),
    ):
        b = mac_run()
        b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9, last], exit_t=exit_t)
        d = classify(b.build())
        assert d.cause == "vanished" and d.confidence == "medium"
        assert line in text_of(d)


def test_the_command_does_not_outlive_whykilled_where_the_kernel_ends_it():
    # On a machine short of memory whykilled can stand still for 20 s, and then both are killed.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    b.signal(9.8, "SIGTERM")
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 9.9, 18.0, 29.8])
    d = classify(b.build())
    assert d.cause == "term-then-kill" and d.facts["grace"] == 20.0
    # Another process of the job, its child, is not killed so. That one can outlive both.
    b.py[555] = stack_samples(555, [1.0, 9.9, 30.0], ppid=b.child_pid)
    assert classify(b.build()).cause == "term-then-kill"
    b.py[555] = stack_samples(555, [1.0, 9.9, 60.0], ppid=b.child_pid)
    d = classify(b.build())
    assert d.cause == "supervisor-gone" and "30.2 s more" in d.summary


def test_whykilled_that_was_slow_before_may_only_have_been_slow_again():
    for pause, cause in ((0.5, "supervisor-gone"), (3.0, "vanished")):
        b = mac_run()
        for row in b.samples[-4:]:
            row["t"] += pause
        last = b.samples[-1]["t"] - b.START
        b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9, last + 6.0])
        assert classify(b.build()).cause == cause


def test_a_python_process_that_exited_long_after_whykilled_stopped():
    b = mac_run()
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9], exit_t=20.0)
    d = classify(b.build())
    assert (
        d.cause == "supervisor-gone" and "a Python process of it exited 15.0 s later" in d.summary
    )
    assert f"pid {b.child_pid}, a Python process of the job, exited at" in text_of(d)
    assert "stack samples" not in text_of(d)


def test_without_stacks_or_pdeathsig_it_is_not_known_whether_the_job_stopped():
    d = classify(mac_run().build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == "whykilled was stopped with no warning"
    assert "Whether the command stopped with it is not recorded" in d.summary


def test_with_pdeathsig_the_command_ended_with_whykilled():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    steady(b)
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "medium"
    assert "(PR_SET_PDEATHSIG), so the command ended with it" in text_of(d)
    assert "So does a SIGKILL to whykilled alone" in d.summary


def test_with_a_helper_on_macos_the_command_ended_with_whykilled():
    b = mac_run()
    b.meta["guarded"] = True
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "medium"
    assert "a helper process of whykilled kills the command when whykilled is killed" in text_of(d)
    assert "So does a SIGKILL to whykilled alone, because the command dies with it" in d.summary
    # So whykilled was there while the command ran on, and wrote nothing.
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9, 15.0])
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert "But whykilled wrote nothing in its last 10.0 s, so a stop request" in d.summary
    # The helper may have been killed as well. The command shows that when it runs on for long.
    b.py[b.child_pid] = stack_samples(b.child_pid, [1.0, 4.9, 95.0])
    d = classify(b.build())
    assert d.cause == "supervisor-gone" and d.confidence == "high"


@pytest.mark.parametrize("guarded", [True, False])
def test_everything_stopped_at_the_macos_warning_level_does_not_claim_calm_memory(guarded):
    warning = {"total": 16 * GIB, "pressure": 2, "free_pct": 34}
    b = RecordBuilder(platform="darwin").baseline(host=warning)
    for i in range(1, 11):
        b.sample(i * 0.5, mem=40 * MIB, host=warning)
    b.meta["guarded"] = guarded
    d = classify(b.build())
    assert d.cause == "vanished" and d.confidence == "low"
    assert d.title == (
        "everything was stopped at once, with no warning"
        if guarded
        else "whykilled was stopped with no warning"
    )
    assert "no sign of memory" not in d.summary
    assert "macOS reported memory pressure at the warning level, one below critical" in d.summary
    assert "macOS memory pressure level was warning" in text_of(d)


def test_whykilled_was_stopped_before_it_had_started_the_command():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.events = [ev for ev in b.events if ev["k"] != "spawn"]
    d = classify(b.build())
    assert d.cause == "unknown" and d.confidence == "medium"
    assert d.title == "whykilled was stopped before the command was started"
    assert "Every process of the job" not in d.summary
    b.cut = True  # a full disk may have had no room for that entry
    assert classify(b.build()).confidence == "low"


def dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def test_a_job_still_running_on_this_host_is_named():
    me = os.getpid()
    b = RecordBuilder(platform="darwin", supervisor_pid=dead_pid(), **pid_space())
    b.child_pid, b.child_start = me, own_start()
    b.baseline(host=CALM_MAC)
    b.sample(0.5, mem=40 * MIB, host=CALM_MAC)
    d = classify(b.build())
    assert d.cause == "supervisor-gone" and d.facts["still_running"] == me
    assert f"the command is still running as pid {me}" in d.summary
    assert any("the command is not killed with whykilled" in item for item in d.checks)
    # Where the command dies with whykilled there is one exception to that.
    b.meta["pdeathsig"] = True
    d = classify(b.build())
    assert d.cause == "supervisor-gone"
    assert any("One that runs as another user, as with `sudo`, does not" in c for c in d.checks)
    assert not any("The command itself dies with whykilled" in item for item in d.checks)
    del b.meta["pdeathsig"]
    # The same pid, but the record's command started before this process did: the pid was
    # reused, and the process behind it now is not the job.
    b.child_start -= 1
    b.events.clear()
    b.baseline(host=CALM_MAC)
    assert classify(b.build()).cause == "vanished"


@pytest.mark.parametrize("system", ["linux", "darwin"])
def test_a_python_process_of_the_job_that_runs_on_is_named(system):
    me, start = os.getpid(), own_start()
    b = RecordBuilder(platform=system, supervisor_pid=dead_pid(), **pid_space())
    if system == "darwin":
        # The hook cannot read the start there, and only macOS gives it as a time.
        if sys.platform != "darwin":
            pytest.skip("macOS gives the start of a process as a time")
        b.START = start / 1e6 - 60.0
        b.meta["started"] = b.START
    b.baseline(host=ROOMY)
    b.sample(0.5, mem=40 * MIB, host=ROOMY)
    b.py[me] = stack_samples(me, [])
    b.py[me].started = b.START + 60.05
    b.py[me].start = start if system == "linux" else None
    d = classify(b.build())
    assert d.cause == "supervisor-gone" and d.facts["still_running"] == me
    assert f"a Python process of the job is still running as pid {me}" in d.summary
    if system == "linux":
        b.py[me].start -= 1
    else:
        b.py[me].started -= 10.0
    assert classify(b.build()).cause == "vanished"


# ---------------------------------------------------------------------- one rounding


@pytest.mark.parametrize("length", [4.0450001, 4.0449999, 59.95001, 0.0050001, 3599.9995])
def test_the_headline_and_the_facts_give_the_same_length(length):
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.exit(length, code=1).final(cg=cg(20 * MIB), host=ROOMY)
    d = classify(b.build())
    assert f"after {fmt_secs(d.facts['duration'])}" in d.headline
