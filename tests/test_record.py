"""The on-disk record: bounded size, survival of torn writes, reading back."""

from __future__ import annotations

import errno
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from conftest import wait_for
from whykilled import record
from whykilled.probes import pid_space
from whykilled.record import (
    AWAY,
    BESIDE,
    HERE,
    RUNS,
    AmbiguousRun,
    EventLog,
    OutputRing,
    RunWriter,
    SampleLog,
    base_dir,
    clean_line,
    fallback_dir,
    find_run,
    is_record_dir,
    is_run_dir,
    list_runs,
    load_record,
    new_run_dir,
    pid_alive,
    place_of,
    prune_runs,
)


def test_base_dir_order_of_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("WHYKILLED_DIR", raising=False)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    assert base_dir() == tmp_path / "state" / "whykilled"
    monkeypatch.setenv("WHYKILLED_DIR", str(tmp_path / "env"))
    assert base_dir() == tmp_path / "env"
    assert base_dir(str(tmp_path / "flag")) == tmp_path / "flag"


def test_the_record_folder_is_absolute_because_the_job_may_change_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert base_dir("records") == tmp_path / "records"
    monkeypatch.setenv("WHYKILLED_DIR", "records")
    assert base_dir() == tmp_path / "records"
    monkeypatch.delenv("WHYKILLED_DIR")
    monkeypatch.setenv("XDG_STATE_HOME", "state")
    assert base_dir() == tmp_path / "state" / "whykilled"
    monkeypatch.setenv("TMPDIR", "tmp")
    assert fallback_dir() == tmp_path / "tmp" / f"whykilled-{os.getuid()}"


def test_without_a_home_directory_records_go_to_the_temporary_folder(monkeypatch):
    # As for a user id that has no account, in a container with no $HOME.
    def unknown():
        raise RuntimeError("Could not determine home directory.")

    monkeypatch.delenv("WHYKILLED_DIR", raising=False)
    monkeypatch.delenv("XDG_STATE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", unknown)
    assert base_dir() == fallback_dir()


def mark(run, make=False, **meta):
    """Give a run directory the meta.json that makes it one of whykilled's own."""
    if make:
        run.mkdir()
    meta = {"format": 1, "whykilled": "0", "id": run.name, **meta}
    (run / "meta.json").write_text(json.dumps(meta))
    return run


def test_new_run_dirs_are_unique_private_and_sorted_by_time(tmp_path):
    first = mark(new_run_dir(tmp_path, now=1_700_000_000.123))
    again = mark(new_run_dir(tmp_path, now=1_700_000_000.123))
    later = mark(new_run_dir(tmp_path, now=1_700_000_100.0))
    assert first != again and first.name.startswith("20231114-221320-123-")
    assert oct(first.stat().st_mode & 0o777) == "0o700"
    assert list_runs(tmp_path) == [first, again, later]
    assert find_run(tmp_path, None) == later
    assert find_run(tmp_path, "20231114-2215") == later  # a prefix of one id
    with pytest.raises(AmbiguousRun) as fits:
        find_run(tmp_path, "20231114-221320")
    assert fits.value.args == (first.name, again.name)
    longer = mark(tmp_path / RUNS / f"{first.name}7", make=True)  # its pid has a digit more
    assert find_run(tmp_path, first.name) == first and find_run(tmp_path, longer.name) == longer
    assert find_run(tmp_path, str(first)) == first  # a path works too
    assert find_run(tmp_path, "nope") is None
    assert find_run(tmp_path / "empty", None) is None


def test_events_and_meta_round_trip(tmp_path):
    writer = RunWriter(tmp_path)
    writer.write_meta({"argv": ["python", "x.py"], "started": 10.0})
    writer.event("spawn", t=10.5, pid=77)
    writer.event("exit", t=12.25, pid=77, signal=9, code=None)
    writer.close()
    rec = load_record(tmp_path)
    assert rec.meta["argv"] == ["python", "x.py"]
    assert rec.child_pid == 77 and rec.started == 10.0
    assert rec.exit == {"t": 12.25, "k": "exit", "pid": 77, "signal": 9, "code": None}
    assert rec.final is None and rec.last_activity() == 12.25


def test_a_line_cut_short_by_a_kill_is_skipped(tmp_path):
    writer = RunWriter(tmp_path)
    writer.event("spawn", t=1.0, pid=5)
    writer.sample({"t": 2.0, "mem": 123})
    writer.close()
    with open(tmp_path / "events.jsonl", "ab") as fh:
        fh.write(b'{"t":3.0,"k":"exi')  # the writer died in the middle of this line
    with open(tmp_path / "samples.jsonl", "ab") as fh:
        fh.write(b'{"t":4.0,"me')
    rec = load_record(tmp_path)
    assert [ev["k"] for ev in rec.events] == ["spawn"]
    assert [s["t"] for s in rec.samples] == [2.0]


class FullDisk:
    """Stands in for os.write: there is room for so many more bytes."""

    def __init__(self, room):
        self.room, self.write = room, os.write

    def __call__(self, fd, data):
        fits = data[: self.room]
        if not fits:
            raise OSError(errno.ENOSPC, "No space left on device")
        self.room -= len(fits)
        return self.write(fd, fits)


def test_what_a_full_disk_has_no_room_for_is_written_later(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path)
    assert (tmp_path / "reserve").stat().st_size == RunWriter.RESERVE
    writer.event("spawn", t=1.0, pid=5)
    disk = FullDisk(20)  # 20 bytes are too few for any row
    monkeypatch.setattr(os, "write", disk)
    writer.event("signal", t=2.0, n=1, name="SIGUSR1")
    writer.event("exit", t=3.0, signal=9)
    writer.sample({"t": 2.5, "mem": 7})
    writer.out("e", b"Traceback (most recent call last):\n", 2.6)
    writer.out("e", b"OSError: [Errno 28] No space left on device\n" + b"-" * 9000 + b"\n", 2.7)
    rec = load_record(tmp_path)
    assert [ev["k"] for ev in rec.events] == ["spawn"] and not rec.samples and not rec.output
    disk.room = 100_000
    writer.use_reserve()
    writer.event("final", t=3.1)
    writer.close()
    assert not (tmp_path / "reserve").exists()
    rec = load_record(tmp_path)
    assert [ev["k"] for ev in rec.events] == ["spawn", "signal", "exit", "final"]
    assert [sample["t"] for sample in rec.samples] == [2.5]
    assert [line.text[:34] for line in rec.output["e"]] == [
        "Traceback (most recent call last):",
        "OSError: [Errno 28] No space left ",
        "-" * 34,
    ]


def test_a_disk_that_stays_full_keeps_the_newest_rows_within_bounds(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path, max_samples=100)
    disk = FullDisk(0)
    monkeypatch.setattr(os, "write", disk)
    for i in range(5000):
        writer.sample({"t": float(i), "mem": i})
        writer.out("o", f"line {i:04d}\n".encode(), float(i))
        writer.event("signal", t=float(i), n=i, name="SIGUSR1")
    assert writer.failed == 15_000
    for out in (writer.samples.out, writer.output.out, writer.events.out):
        assert sum(map(len, out.rows)) <= out.LATE
    assert len(writer.samples.rows) <= 100 and len(writer.events.rows) <= writer.events.max_rows
    disk.room = RunWriter.RESERVE  # what use_reserve() gives back
    writer.use_reserve()
    writer.close()
    rec = load_record(tmp_path)
    assert rec.samples[-1]["t"] == 4999.0 and rec.events[-1]["n"] == 4999
    numbers = [int(line.text.split()[1]) for line in rec.output["o"][1:]]
    assert numbers == list(range(numbers[0], 5000)) and len(numbers) > 200
    assert not list(tmp_path.glob("*.tmp"))


def test_a_disk_that_is_full_when_the_output_goes_on_in_the_other_file(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path, output_bytes=40_000)
    disk = FullDisk(40_000)  # enough for one file, and for half of a row in the other
    monkeypatch.setattr(os, "write", disk)
    for i in range(3000):
        writer.out("o", f"line {i:04d}\n".encode(), float(i))
        if i == 2990:
            assert disk.room == 0
            assert b"\n" not in (tmp_path / "output.1.jsonl").read_bytes()
            disk.room = 50_000
    writer.close()
    numbers = [int(line.text.split()[1]) for line in load_record(tmp_path).output["o"]]
    assert numbers[0] == 0 and numbers[-200:] == list(range(2800, 3000))


def test_a_row_that_lacks_only_the_end_of_its_line_is_not_written_twice(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path)
    for text, room in (("first line\n", 1000), ("second line\n", -1), ("third line\n", 1000)):
        row = len(json.dumps({"t": 1.0, "s": "o", "d": text}, separators=(",", ":")) + "\n")
        with monkeypatch.context() as patch:
            patch.setattr(os, "write", FullDisk(row + room if room < 0 else room))
            writer.out("o", text.encode(), 1.0)
    writer.close()
    lines = [line.text for line in load_record(tmp_path).output["o"]]
    assert lines == ["first line", "second line", "third line"]


def test_the_record_says_when_the_disk_had_no_room_for_samples(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path)
    disk = FullDisk(1000)
    monkeypatch.setattr(os, "write", disk)
    for t, room in ((1.0, 0), (2.0, 0), (3.0, 1000), (4.0, 1000), (5.0, 0), (6.0, 0), (7.0, 0)):
        disk.room = room
        writer.sample({"t": t, "mem": 7})
    assert writer.full == [5.0, 7.0]  # the last time, and not the one before that
    assert load_record(tmp_path).full is None
    disk.room = 1000
    writer.use_reserve()
    writer.event("final", t=7.1, full=writer.full)
    writer.close()
    rec = load_record(tmp_path)
    assert rec.full == (5.0, 7.0) and not rec.cut
    assert [sample["t"] for sample in rec.samples] == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


@pytest.mark.parametrize("value", [[1.0], [1.0, "x"], [1.0, 2.0, 3.0], {"a": 1}, 5.0, [-1.0, 2.0]])
def test_a_full_disk_with_times_that_make_no_sense_is_dropped(tmp_path, value):
    (tmp_path / "events.jsonl").write_text(json.dumps({"t": 1.0, "k": "final", "full": value}))
    assert load_record(tmp_path).full is None


def test_a_stop_request_gets_into_the_record_of_a_full_disk(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path)
    writer.event("spawn", t=1.0, pid=5)
    disk = FullDisk(0)
    monkeypatch.setattr(os, "write", disk)
    writer.sample({"t": 2.0})
    writer.insist()  # everything that happened is in the record: the reserve stays for the end
    reserve = (tmp_path / "reserve").stat
    assert reserve().st_size == RunWriter.RESERVE
    truncate = os.truncate

    def room_again(path, size):
        disk.room += reserve().st_size - size
        truncate(path, size)

    monkeypatch.setattr(os, "truncate", room_again)
    for n in range(1, 7):
        writer.event("signal", t=2.0 + n, n=n, name="SIGTERM")
        writer.insist()
        disk.room = 0  # the job has written what room was left
        rec = load_record(tmp_path)  # a kill can come now
        if n <= 4:
            assert [ev["k"] for ev in rec.events] == ["spawn"] + ["signal"] * n
            assert reserve().st_size == RunWriter.RESERVE - n * RunWriter.URGENT
    assert len(rec.events) == 5 and reserve().st_size == RunWriter.RESERVE // 2  # for the end
    disk.room = RunWriter.RESERVE // 2  # what is left of it
    writer.use_reserve()
    assert len(load_record(tmp_path).events) == 7
    writer.close()


def test_a_log_that_ends_in_the_midst_of_a_line_is_noticed(tmp_path):
    writer = RunWriter(tmp_path)
    writer.event("spawn", t=1.0, pid=5)
    writer.sample({"t": 2.0, "mem": 123})
    writer.close()
    assert not load_record(tmp_path).cut
    with open(tmp_path / "samples.jsonl", "ab") as fh:
        fh.write(b'{"t":2.5,"me')
    assert load_record(tmp_path).cut


def test_a_failed_write_is_counted_and_not_raised(tmp_path):
    writer = RunWriter(tmp_path)
    os.close(writer.events.out.fd)  # as if the disk went away
    writer.event("spawn", pid=1)
    assert writer.failed == 1
    writer.events.out.fd = -1
    writer.close()


def test_the_event_log_drops_the_oldest_of_very_many_signals_and_nothing_else(tmp_path):
    path = tmp_path / "events.jsonl"
    log = EventLog(path, max_rows=100)
    log.append({"t": 0.0, "k": "spawn", "pid": 7})
    for n in range(1, 1001):
        log.append({"t": float(n), "k": "signal", "n": n, "name": "SIGUSR1"})
        if n == 500:
            log.append({"t": 500.2, "k": "note", "text": "half way"})
        if n == 1000:
            log.append({"t": 1000.1, "k": "signal", "n": 1001, "name": "SIGTERM"})
        log.append({"t": n + 0.2, "k": "passed", "n": n, "to": "command"})
    log.append({"t": 1000.4, "k": "passed", "n": 1001, "to": "command"})
    log.append({"t": 1001.0, "k": "exit", "signal": 9})
    log.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row for row in rows if row["k"] not in ("signal", "passed")] == [
        {"t": 0.0, "k": "spawn", "pid": 7},
        {"t": 500.2, "k": "note", "text": "half way"},
        {"t": 1001.0, "k": "exit", "signal": 9},
    ]
    signals = [row["n"] for row in rows if row["k"] == "signal"]
    assert 25 <= len(signals) <= 50
    assert signals == list(range(signals[0], 1002))  # the last ones, without a gap
    assert set(signals) <= {row["n"] for row in rows if row["k"] == "passed"}
    assert not (tmp_path / "events.tmp").exists()


def test_the_event_log_keeps_the_last_of_very_many_lines_of_the_kernel_log(tmp_path):
    # A job whose workers are OOM-killed again and again: what counts is the last one.
    log = EventLog(tmp_path / "events.jsonl", max_rows=100)
    log.append({"t": 0.0, "k": "signal", "n": 1, "name": "SIGHUP"})
    for n in range(1000):
        log.append({"t": float(n), "k": "kmsg", "line": str(n)})
    log.append({"t": 1000.0, "k": "counted", "n": 2, "kills": [1000, 1000]})
    log.close()
    rows = [json.loads(line) for line in log.path.read_text().splitlines()]
    assert [row["k"] for row in rows if row["k"] != "kmsg"] == ["signal", "counted"]
    lines = [int(row["line"]) for row in rows if row["k"] == "kmsg"]
    assert 50 <= len(lines) <= 100 and lines == list(range(lines[0], 1000))


def test_sample_log_thins_old_samples_and_stays_bounded(tmp_path):
    path = tmp_path / "samples.jsonl"
    log = SampleLog(path, max_rows=100)
    for i in range(5000):
        log.append({"t": float(i), "mem": i})
    log.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) <= 100
    times = [row["t"] for row in rows]
    assert times == sorted(times)
    assert times[0] == 0.0  # the first sample is never dropped
    assert times[-1] == 4999.0
    assert times[-40:] == [float(i) for i in range(4960, 5000)]  # the recent part is complete
    assert not (tmp_path / "samples.tmp").exists()


def test_sample_log_file_matches_memory_after_compaction(tmp_path):
    path = tmp_path / "samples.jsonl"
    log = SampleLog(path, max_rows=8)
    for i in range(9):  # the ninth sample triggers one compaction
        log.append({"t": float(i)})
    on_disk = [json.loads(line)["t"] for line in path.read_text().splitlines()]
    assert on_disk == [0.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    log.append({"t": 9.0})  # appends go to the rewritten file
    log.close()
    assert json.loads(path.read_text().splitlines()[-1])["t"] == 9.0


def test_output_ring_keeps_the_recent_output_within_two_segments(tmp_path):
    writer = RunWriter(tmp_path, output_bytes=2000)
    for i in range(1000):
        writer.out("o", f"line {i:04d}\n".encode(), 100.0 + i)
    writer.close()
    sizes = [os.path.getsize(tmp_path / f"output.{i}.jsonl") for i in (0, 1)]
    assert max(sizes) < 2200 and sum(sizes) < 4400
    lines = load_record(tmp_path).output["o"]
    texts = [line.text for line in lines]
    assert texts[-1] == "line 0999"
    numbers = [int(text.split()[1]) for text in texts]
    assert numbers == list(range(numbers[0], 1000))  # no gap inside what was kept
    assert 20 < len(numbers) < 200
    assert lines[-1].t == 1099.0


def test_a_lot_of_output_opens_no_file_again(tmp_path, monkeypatch):
    writer = RunWriter(tmp_path, output_bytes=2000)
    opened = []
    monkeypatch.setattr(os, "open", lambda *args, **more: opened.append(args))
    for i in range(1000):
        writer.out("o", f"line {i:04d}\n".encode(), 100.0 + i)
    monkeypatch.undo()
    assert opened == []
    writer.close()
    assert load_record(tmp_path).output["o"][-1].text == "line 0999"


def test_one_very_large_read_still_ends_each_segment_near_its_size(tmp_path):
    writer = RunWriter(tmp_path, output_bytes=65536)
    block = "".join(f"line {i:06d} " + "x" * 40 + "\n" for i in range(6000))
    writer.out("o", block.encode(), 5.0)  # 318 KB in one call
    writer.close()
    sizes = [os.path.getsize(tmp_path / f"output.{i}.jsonl") for i in (0, 1)]
    assert max(sizes) < 65536 + 2 * OutputRing.PIECE
    numbers = [int(line.text.split()[1]) for line in load_record(tmp_path).output["o"]]
    assert numbers == list(range(numbers[0], 6000)) and len(numbers) > 500


def test_output_lines_split_across_writes_and_streams(tmp_path):
    writer = RunWriter(tmp_path)
    writer.out("o", b"first li", 1.0)
    writer.out("e", b"warning: x\n", 1.5)
    writer.out("o", b"ne\nsecond line\nunfinished", 2.0)
    writer.close()
    out = load_record(tmp_path).output
    assert [line.text for line in out["o"]] == ["first line", "second line", "unfinished"]
    assert [line.text for line in out["e"]] == ["warning: x"]
    assert out["o"][0].t == 2.0  # a line is stamped when it was completed


def test_output_decoding_survives_split_and_invalid_bytes(tmp_path):
    writer = RunWriter(tmp_path)
    data = "naïve café\n".encode()
    writer.out("o", data[:3], 1.0)  # cuts the two-byte character in half
    writer.out("o", data[3:], 1.0)
    writer.out("o", b"bad \xff byte\n", 2.0)
    writer.close()
    texts = [line.text for line in load_record(tmp_path).output["o"]]
    assert texts == ["naïve café", "bad � byte"]


def test_first_partial_line_after_rotation_is_dropped(tmp_path):
    ring = OutputRing(tmp_path, seg_bytes=200)
    for i in range(40):
        ring.write("o", f"chunk{i:02d} " + ("\n" if i % 4 == 3 else ""), float(i))
    ring.close()
    texts = [line.text for line in load_record(tmp_path).output["o"]]
    # Every kept line is a whole line: four chunks, in order.
    for text in texts[:-1] if not texts[-1].endswith("39") else texts:
        parts = text.split()
        assert len(parts) == 4
        first = int(parts[0][5:])
        assert first % 4 == 0 and parts == [f"chunk{first + k:02d}" for k in range(4)]


def test_clean_line_strips_escape_codes_and_keeps_the_last_overwrite():
    assert clean_line("\x1b[32mgreen\x1b[0m text\r") == "green text"
    assert clean_line("  5%|#   |\r 50%|##  |\r100%|####|") == "100%|####|"
    assert clean_line("\x1b]0;window title\x07plain") == "plain"
    assert clean_line("tab\tkept, bell\x07 gone") == "tab\tkept, bell gone"


def dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


def ended(run):
    (run / "events.jsonl").write_text('{"t":1.0,"k":"end"}\n')
    return run


def test_prune_keeps_the_newest_and_spares_live_runs(tmp_path):
    runs = [mark(new_run_dir(tmp_path, now=1_700_000_000.0 + i)) for i in range(5)]
    here = pid_space()
    live = mark(runs[0], supervisor_pid=os.getpid(), **here)
    ended(mark(runs[1], supervisor_pid=os.getpid(), **here))  # its pid was used again
    mark(runs[2], supervisor_pid=dead_pid(), **here)  # whykilled itself was killed
    assert prune_runs(tmp_path, keep=2) == 2
    assert list_runs(tmp_path) == [live, runs[3], runs[4]]


OTHER_PLACES = {
    "another machine": {"host": "node-17", "boot_id": "0f1e", "pid_ns": "pid:[4026531836]"},
    "another machine, with no boot id": {"host": "node-17", "boot_id": None, "pid_ns": None},
    "this machine before a restart": {**pid_space(), "boot_id": "0f1e"},
    "another container on this machine": {**pid_space(), "pid_ns": "pid:[4026539999]"},
}
if sys.platform.startswith("linux"):
    # The kernel gives the number of a namespace that has ended to a later one.
    earlier = {**pid_space(), "pid_ns_start": 10**12}
    OTHER_PLACES["a container whose number this one has got"] = earlier


@pytest.mark.parametrize("place", OTHER_PLACES)
@pytest.mark.parametrize("pid", ["alive here", "dead here"])
def test_prune_spares_a_run_that_another_machine_is_still_writing(tmp_path, place, pid):
    # A home directory that several machines share. Pids of one mean nothing on another.
    run = mark(
        new_run_dir(tmp_path, now=1_700_000_000.0),
        supervisor_pid=os.getpid() if pid == "alive here" else dead_pid(),
        **OTHER_PLACES[place],
    )
    (run / "samples.0.jsonl").write_text("{}\n")
    assert prune_runs(tmp_path, keep=0) == 0 and run.exists()
    # Nothing was written to it for more than a day: whykilled was killed there.
    for path in run.iterdir():
        os.utime(path, (time.time() - 90_000, time.time() - 90_000))
    assert prune_runs(tmp_path, keep=0) == 1 and not run.exists()
    again = ended(mark(new_run_dir(tmp_path, now=1_700_000_000.0), **OTHER_PLACES[place]))
    assert prune_runs(tmp_path, keep=0) == 1 and not again.exists()  # it has ended


def test_where_a_pid_means_something(tmp_path):
    here = pid_space()
    assert here["host"] and here["boot_id"]
    for key in ("pid_ns", "pid_ns_start"):
        assert (here[key] is not None) == sys.platform.startswith("linux")
    assert place_of(here) == place_of({**here, "host": "renamed"}) == HERE
    assert place_of({}) == place_of({"host": here["host"]}) == AWAY
    for name, place in OTHER_PLACES.items():
        assert place_of(place) == (BESIDE if "container" in name else AWAY), name


def test_a_namespace_number_that_was_given_out_again(monkeypatch):
    here = {"host": "a", "boot_id": "0f1e", "pid_ns": "pid:[4026535711]", "pid_ns_start": 1021591}
    monkeypatch.setattr(record, "pid_space", lambda: here)
    assert place_of(here) == HERE
    assert place_of({**here, "pid_ns_start": 1019694}) == BESIDE  # it was another container
    assert place_of({**here, "pid_ns_start": None}) == HERE  # /proc/1 may be hidden


def _state(pid: int) -> str:
    with open(f"/proc/{pid}/stat") as fh:
        return fh.read().rsplit(")", 1)[1].split()[0]


def test_a_zombie_is_not_alive(tmp_path):
    proc = subprocess.Popen(["true"])
    if not os.path.exists(f"/proc/{proc.pid}/stat"):
        proc.wait()
        pytest.skip("no /proc here")
    wait_for(lambda: _state(proc.pid) == "Z")
    try:
        assert not pid_alive(proc.pid)  # exited, and not reaped yet
    finally:
        proc.wait()
    assert pid_alive(os.getpid())


def test_only_directories_that_whykilled_made_are_runs(tmp_path):
    ours = ended(mark(new_run_dir(tmp_path, now=1_700_000_000.0)))
    assert is_run_dir(ours) and is_record_dir(ours)
    runs = tmp_path / RUNS
    bare = runs / "20231114-221321-000-1"  # a run's name and nothing else
    bare.mkdir()
    other = runs / "20231114-221321-000-2"  # another tool's meta.json
    other.mkdir()
    (other / "meta.json").write_text(json.dumps({"id": other.name, "version": 3}))
    moved = runs / "20231114-221321-000-3"  # a record of ours under another run's name
    moved.mkdir()
    (moved / "meta.json").write_text(json.dumps({"format": 1, "whykilled": "0", "id": "x"}))
    (runs / "20231114-221321-000-4").symlink_to(ours)  # a link to a real run
    (runs / "notes").mkdir()
    assert not any(is_run_dir(p) for p in (bare, other, moved, runs / "20231114-221321-000-4"))
    assert is_record_dir(moved) and not is_record_dir(other) and not is_record_dir(bare)
    assert list_runs(tmp_path) == [ours]
    assert find_run(tmp_path, str(bare)) is None  # a path must lead to a record of ours
    assert prune_runs(tmp_path, keep=0) == 1
    assert sorted(p.name for p in runs.iterdir()) == [
        "20231114-221321-000-1",
        "20231114-221321-000-2",
        "20231114-221321-000-3",
        "20231114-221321-000-4",
        "notes",
    ]


def test_the_meta_flags_of_this_version_survive_loading(tmp_path):
    writer = RunWriter(tmp_path)
    writer.write_meta(
        {"format": 1, "whykilled": "0", "pdeathsig": True, "no_gpu": True, "job_group": "own"}
    )
    writer.write_meta(
        {
            "format": 1,
            "whykilled": "0",
            "pdeathsig": True,
            "no_gpu": False,
            "job_group": "own",
            "pid1": "yes",  # of the wrong type: dropped
        }
    )
    writer.close()
    meta = load_record(tmp_path).meta
    assert meta["pdeathsig"] is True and meta["no_gpu"] is False and meta["job_group"] == "own"
    assert "pid1" not in meta


def test_a_null_stays_and_a_value_of_the_wrong_type_goes(tmp_path):
    writer = RunWriter(tmp_path)
    writer.event("exit", t=5.0, pid=7, signal=None, code=3)
    writer.event("exit", t=6.0, pid="7", signal="9x", code=None)
    writer.close()
    first, second = load_record(tmp_path).events
    assert first == {"t": 5.0, "k": "exit", "pid": 7, "signal": None, "code": 3}
    assert second == {"t": 6.0, "k": "exit", "code": None}


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads files whatever their mode")
def test_a_record_file_that_cannot_be_read_is_an_error_and_not_an_empty_file(tmp_path):
    writer = RunWriter(tmp_path)
    writer.event("spawn", t=1.0, pid=7)
    writer.close()
    os.chmod(tmp_path / "events.jsonl", 0)
    try:
        with pytest.raises(PermissionError):
            load_record(tmp_path)
    finally:
        os.chmod(tmp_path / "events.jsonl", 0o600)
    assert load_record(tmp_path / "missing").events == []  # missing files are no error


# ------------------------------------------------------------------------ stack records


def _segment(path, seq, lines, before="", **more):
    header = {"v": 1, "pid": 4242, "ppid": 1, "seq": seq, "t": 50.0 + seq, "interval": 0.1}
    header["argv"] = ["python", "train.py"]
    header.update(more)
    text = "H " + json.dumps(header) + "\n" + "".join(line + "\n" for line in lines)
    path.write_text(before + text)


def test_stack_segments_are_joined_in_order(tmp_path):
    # Segment 1 is the older one here: the ring has wrapped once more since.
    _segment(
        tmp_path / "py-4242.1",
        1,
        ['C [0, "/app/train.py", "<module>", 1]', 'T [7, "MainThread"]', "S 60.000 7=0:10"],
    )
    _segment(
        tmp_path / "py-4242.0",
        2,
        [
            'C [0, "/app/train.py", "step", 20]',
            'C [1, "/app/train.py", "<module>", 1]',
            'T [7, "MainThread"]',
            'T [9, "loader"]',
            "S 61.000 7=0:22,1:40 9=0:25,+",
            "L 0.480",
            "= 61.100",
            "S 61.2",  # torn: the process was killed in the middle of this write
        ],
    )
    (tmp_path / "py-4242.0").write_text((tmp_path / "py-4242.0").read_text()[:-1])
    rec = load_record(tmp_path).py[4242]
    assert rec.argv == ["python", "train.py"] and rec.started == 51.0
    assert [s.t for s in rec.samples] == [60.0, 61.0, 61.1]
    assert [s.lag for s in rec.samples] == [0.0, 0.0, 0.48]
    assert rec.names == {7: "MainThread", 9: "loader"}
    last = rec.last
    assert [(f.func, f.line) for f in last.threads[7]] == [("step", 22), ("<module>", 40)]
    assert [(f.func, f.line) for f in last.threads[9]] == [("step", 25)]
    assert last.cut == frozenset({9})
    # Code ids are per segment: id 0 means "<module>" in the older one.
    assert rec.samples[0].threads[7][0].func == "<module>"
    assert rec.exit_t is None


def test_a_stack_that_a_full_disk_cut_short_is_not_taken_for_a_whole_one(tmp_path):
    # The sampler puts a zero byte at the end of what is left of such a line.
    whole = ['C [0, "/app/a.py", "f", 1]', 'C [1, "/app/a.py", "g", 9]', "S 61.000 7=0:3,1:12"]
    for torn in (
        "S 62",
        "S 62.000",
        "S 62.000 ",
        "S 62.000 7=0:3",
        "S 62.000 7=0:3,1:12",
        "= 62",
        "",
    ):
        again = ["L 4.000", torn + "\0", *whole[:2], "S 63.000 7=1:10"]
        _segment(tmp_path / "py-4242.0", 0, whole + again)
        rec = load_record(tmp_path).py[4242]
        assert [(sample.t, sample.lag) for sample in rec.samples] == [(61.0, 0.0), (63.0, 0.0)]
        assert [frame.line for frame in rec.last.threads[7]] == [10] and not rec.cut
        assert rec.no_room == [(61.0, 63.0)]  # where that write was
    # An exit, and that no samples are taken from then on, count only when they are whole.
    for torn in ("X 6", "X 62.000", "N 62.000 clo"):
        _segment(tmp_path / "py-4242.0", 0, [*whole, torn + "\0"])
        rec = load_record(tmp_path).py[4242]
        assert rec.exit_t is None and rec.blind is None


def test_the_stack_record_marks_where_a_write_found_no_room(tmp_path):
    # Each write that comes after one that failed begins with "\0\n". The mark is between the
    # last whole line with a time before the failure and the first one after it.
    path = tmp_path / "py-4242.0"
    stacks = ['C [0, "/app/a.py", "f", 1]', "S 61.000 7=0:3"]
    for lines, marks in (
        ([*stacks, "= 62.000", "X 63.000"], []),
        ([*stacks, "\0", "\0", "X 70.000"], [(61.0, 70.0)]),  # two failed, then the exit mark
        (["\0", *stacks, "\0", "N 66.000 closed"], [(50.0, 61.0), (61.0, 66.0)]),
        ([*stacks, "L 1.000", "\0", 'T [7, "MainThread"]', "= 64.000"], [(61.0, 64.0)]),
    ):
        _segment(path, 0, lines)
        rec = load_record(tmp_path).py[4242]
        assert rec.no_room == marks, lines
        assert not rec.cut
    # One that the reader cannot place: the header has no time.
    path.write_text('H {"v": 1, "pid": 4242, "seq": 0}\n\0\nX 63.000\n')
    assert load_record(tmp_path).py[4242].no_room == [(None, 63.0)]
    # The ring: each segment holds its own marks.
    _segment(tmp_path / "py-4242.1", 1, [*stacks[:1], "\0", "S 65.000 7=0:4"])
    _segment(path, 0, [*stacks, "\0", "S 62.000 7=0:5"])
    assert load_record(tmp_path).py[4242].no_room == [(61.0, 62.0), (51.0, 65.0)]


def test_a_mark_in_front_of_a_segment_start_is_placed_after_the_segment_before(tmp_path):
    # The hook tries a start that found no room again before the next line, and the mark of
    # the failure is in front of it. The reader took it for one from before the first sample.
    stacks = ['C [0, "/app/a.py", "f", 1]', "S 61.000 7=0:3"]
    _segment(tmp_path / "py-4242.0", 0, stacks)
    _segment(tmp_path / "py-4242.1", 1, [stacks[0], "S 66.000 7=0:4"], before="\0\n", t=65.0)
    assert load_record(tmp_path).py[4242].no_room == [(61.0, 65.0)]
    # The first segment of a process has none before it, and neither has one whose segment
    # before is gone: such a mark can be from any time before the start.
    for seq in (0, 3):
        (tmp_path / "py-4242.0").write_text("")
        _segment(tmp_path / "py-4242.1", seq, stacks, before="\0\n", t=60.0)
        assert load_record(tmp_path).py[4242].no_room == [(None, 60.0)]


def test_a_process_began_no_later_than_its_sampler_was_made(tmp_path):
    # On a full disk, the only start that gets in can be the one before the exit mark, and the
    # report said that a process which ran for seconds ended before its first sample.
    _segment(tmp_path / "py-4242.0", 0, ["X 63.000"], before="\0\n", t=63.0, born=60.0)
    rec = load_record(tmp_path).py[4242]
    assert (rec.started, rec.exit_t, rec.no_room) == (60.0, 63.0, [(None, 63.0)])


def test_a_stack_record_that_a_full_disk_has_ended_is_noticed(tmp_path):
    path = tmp_path / "py-4242.0"
    stacks = ['C [0, "/app/a.py", "f", 1]', "S 61.000 7=0:3"]
    _segment(path, 0, stacks)
    (tmp_path / "py-4242.1").write_text("")  # not used yet, as in most records
    assert not load_record(tmp_path).py[4242].cut
    path.write_text(path.read_text() + "S 61.100 7=0")
    assert load_record(tmp_path).py[4242].cut
    # A file that ends with a whole line is no sign of it, whatever its size.
    _segment(path, 0, stacks, argv=[""])
    missing = 4096 - path.stat().st_size
    _segment(path, 0, stacks, argv=["x" * missing])
    assert path.stat().st_size == 4096 and not load_record(tmp_path).py[4242].cut


@pytest.mark.parametrize(
    "start, cut",
    [
        ("", False),  # it was ended at once, or there was no room for a line
        ('H {"v": 1, "pid": 42', True),
        ('H {"v": 1, "pid": 42\0\nS 1.000 7=\n', True),  # the hook writes it anew next time
        ('\0\nH {"v": 1, "pid": 42', True),  # and with the mark of the try before
    ],
)
def test_a_process_whose_stacks_found_no_room_at_all_is_in_the_record(tmp_path, start, cut):
    (tmp_path / "py-4242.0").write_text(start)
    (tmp_path / "py-4242.1").write_text("")
    rec = load_record(tmp_path).py[4242]
    assert rec.cut == cut and not rec.samples and rec.started is None


def test_stacks_of_a_program_that_restarted_itself_are_those_of_the_last_start(tmp_path):
    # os.execv() keeps the pid: the new program writes segment 0, and segment 1 of the one
    # before it, with higher numbers, is still there.
    before = ['C [0, "/app/old.py", "wait", 1]', "S 70.000 7=0:10"]
    _segment(tmp_path / "py-4242.1", 9, before, born=50.0, argv=["python", "old.py"])
    after = ['C [0, "/app/new.py", "work", 1]', "S 71.000 8=0:20"]
    _segment(tmp_path / "py-4242.0", 0, after, born=70.5, argv=["python", "new.py"])
    rec = load_record(tmp_path).py[4242]
    assert rec.argv == ["python", "new.py"]
    assert [(s.t, s.threads[8][0].func) for s in rec.samples] == [(71.0, "work")]


def test_crash_stacks_from_after_the_run_are_not_part_of_it(tmp_path):
    crash = "Fatal Python error: Segmentation fault\n\nStack\n"
    for pid in (10, 20):
        (tmp_path / f"fault-{pid}.txt").write_text(crash)
    assert set(load_record(tmp_path).faults) == {10, 20}  # nothing says which came later
    end = {"t": 60.0, "k": "end", "crashed": [10]}
    (tmp_path / "events.jsonl").write_text(json.dumps(end) + "\n")
    rec = load_record(tmp_path)
    assert set(rec.faults) == {10} and rec.watched == {10, 20}


def test_stack_record_exit_marker_and_garbage(tmp_path):
    _segment(
        tmp_path / "py-4242.0",
        0,
        ['C [0, "/app/a.py", "f", 1]', "S 10.000 1=0:3", "?? what", "S nonsense", "X 10.500"],
    )
    (tmp_path / "py-77.0").write_text("not a header\n")
    (tmp_path / "py-78.0").write_text("not a header either")
    (tmp_path / "fault-4242.txt").write_text("Fatal Python error: Segmentation fault\n\nStack\n")
    (tmp_path / "fault-5.txt").write_text("")
    rec = load_record(tmp_path)
    assert set(rec.py) == {4242}
    assert rec.py[4242].exit_t == 10.5 and len(rec.py[4242].samples) == 1
    assert rec.faults == {4242: "Fatal Python error: Segmentation fault\n\nStack"}
    assert rec.watched == {5, 4242}
    assert rec.last_activity() == 10.5


def test_loading_an_empty_directory(tmp_path):
    rec = load_record(tmp_path)
    assert rec.meta == {} and rec.events == [] and rec.py == {}
    assert rec.started is None and rec.child_pid is None and rec.last_activity() is None
