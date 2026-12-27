"""The text and JSON reports, rendered from synthetic records."""

from __future__ import annotations

import os

import pytest

from conftest import GIB, MIB, RecordBuilder, cg, host
from whykilled import report
from whykilled.classify import classify
from whykilled.probes import pid_space, process_start
from whykilled.record import Frame, PyRecord, StackSample
from whykilled.report import SOURCE_MOST, one_line, pick_python, render, to_json

START = RecordBuilder.START
ROOMY = host(8 * GIB)


def stack(*funcs: str, file: str = "/app/train.py") -> list[Frame]:
    """Frames named innermost first, the way a sample stores them."""
    return [Frame(file, 10 + i, func) for i, func in enumerate(funcs)]


def python(pid: int, samples: list[StackSample], **more) -> PyRecord:
    names = {tid: name for tid, name in ((1, "MainThread"), (2, "loader"), (3, "writer"))}
    return PyRecord(pid=pid, started=START, interval=0.1, samples=samples, names=names, **more)


def killed(b: RecordBuilder | None = None) -> RecordBuilder:
    """A run that an outside SIGKILL ended after ten seconds, with calm counters."""
    b = b or RecordBuilder()
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    for i in range(1, 21):
        b.sample(i * 0.5, mem=70 * MIB, cg=cg(80 * MIB), host=ROOMY)
    return b.exit(10.2, signal=9).final(cg=cg(30 * MIB), host=ROOMY)


def text_of(b: RecordBuilder, **options) -> str:
    rec = b.build()
    return render(rec, classify(rec), **options)


def flat(text: str) -> str:
    """The report with its line wrapping undone."""
    return " ".join(text.split())


def test_sections_come_in_a_fixed_order():
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: stack("step", "train", "<module>")})])
    b.out(9.9, "epoch 3 step 120", "o").out(10.0, "warning: slow batch", "e")
    text = text_of(b)
    order = [
        "whykilled: `python train.py` was killed by SIGKILL after 10.2 s (exit status 137)",
        "Likely cause: SIGKILL sent by a process, with no memory pressure  [confidence: high]",
        "Evidence",
        "Last Python stack (most recent call last)",
        "Last stderr (last line 0.20 s before the end)",
        "Last stdout (last line 0.30 s before the end)",
        "Not observable",
        "Check next",
        "Record: /nonexistent/run",
    ]
    positions = [text.index(item) for item in order]
    assert positions == sorted(positions)
    assert "  | epoch 3 step 120" in text and "  | warning: slow batch" in text
    assert text.endswith("Record: /nonexistent/run\n")


def test_the_stack_is_printed_outermost_frame_first_like_a_traceback():
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: stack("step", "train", "<module>")})])
    lines = text_of(b).splitlines()
    at = lines.index("Last Python stack (most recent call last)")
    assert lines[at + 1] == "  pid 100, thread MainThread, sampled 0.10 s before the end"
    assert lines[at + 2 : at + 5] == [
        '    File "/app/train.py", line 12, in <module>',
        '    File "/app/train.py", line 11, in train',
        '    File "/app/train.py", line 10, in step',
    ]


def test_source_lines_are_shown_only_for_files_unchanged_since_the_run_began(tmp_path):
    source = tmp_path / "job.py"
    source.write_text("import time\n\ntime.sleep(60)\n")
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: [Frame(str(source), 3, "<module>")]})])
    os.utime(source, (START - 100, START - 100))
    assert "      time.sleep(60)" in text_of(b)
    os.utime(source, (START + 5, START + 5))  # edited while the job ran
    assert "time.sleep(60)" not in text_of(b)


def test_a_source_line_brings_no_escape_codes_to_the_terminal(tmp_path):
    source = tmp_path / "job.py"
    source.write_text("work()  # \x1b[31mRED\x1b[0m \x1b]0;title\x07 \x9b2J done\n")
    os.utime(source, (START - 100, START - 100))
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: [Frame(str(source), 1, "<module>")]})])
    text = text_of(b)
    assert "      work()  # RED" in text and "done\n" in text
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in text.replace("\n", ""))


def test_the_names_in_a_stack_are_shown_as_they_are_with_what_a_terminal_would_act_on(tmp_path):
    # Without the mark, the name is that of another file. Its lines are not those of the job.
    path = tmp_path / "jo\u2066b.py"
    for file, line in ((path, "work()"), (tmp_path / "job.py", "of_another_file()")):
        file.write_text(line + "\n")
        os.utime(file, (START - 100, START - 100))
    b = killed()
    frames = [Frame(str(path), 1, "wo\x1b[2Jrk")]
    b.py[100] = python(100, [StackSample(START + 10.1, {1: frames, 2: frames})])
    b.py[100].names = {1: "ma\u202ein", 2: "two\nlines"}
    text = text_of(b)
    assert f'    File "{tmp_path}/jo\\u2066b.py", line 1, in wo\\x1b[2Jrk\n      work()\n' in text
    assert "  pid 100, thread ma\\u202ein, sampled" in text
    assert "    + 1 more threads (two\\nlines); --all prints them\n" in text
    rec = b.build()
    found = to_json(rec, classify(rec))["stack"]  # exact, because JSON writes such characters out
    assert found["frames"] == [{"file": str(path), "line": 1, "func": "wo\x1b[2Jrk"}]
    assert found["thread"] == "ma\u202ein"


SOURCES = {
    "utf-8": ("# one\nprint('\u00e9')\n".encode(), "print('\u00e9')"),
    "a byte order mark": ("\ufeff# one\nprint('\u00e9')\n".encode(), "print('\u00e9')"),
    "latin-1": ("# coding: latin-1\nprint('\u00e9')\n".encode("latin-1"), "print('\u00e9')"),
    "lines of Windows": (b"# one\r\nprint(2)\r\n", "print(2)"),
    "lines of an old Mac": (b"# one\rprint(2)\r", "print(2)"),
    "no end of the line": (b"\n\tprint(2)", "print(2)"),
    "a long line": (
        b"#\nx = '" + "\u00e9".encode() * 500,
        "x = '" + "\u00e9" * 192 + "...",
    ),
    "no such line": (b"# one\n", None),
    "an empty line": (b"# one\n   \n", None),
    "not in its encoding": (b"# one\nprint('\xe9')\n", None),
    "an unknown encoding": (b"# coding: nonsense\nprint(2)\n", None),
    "no encoding of text": (b"# coding: zlib\nprint(2)\n", None),
    "as long as may be": (b"#\nprint(2)\n".ljust(SOURCE_MOST, b"\n"), "print(2)"),
    "too long": (b"#\nprint(2)\n".ljust(SOURCE_MOST + 1, b"\n"), None),
}


@pytest.mark.parametrize("source", SOURCES)
def test_the_source_line_is_the_one_that_python_ran(tmp_path, source):
    path = tmp_path / "job.py"
    data, line = SOURCES[source]
    path.write_bytes(data)
    os.utime(path, (START - 100, START - 100))
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: [Frame(str(path), 2, "work")]})])
    _, _, after = text_of(b).partition(f'    File "{path}", line 2, in work\n')
    assert after.partition("\n")[0] == ("" if line is None else f"      {line}")


def test_a_source_that_is_no_regular_file_is_not_even_opened(tmp_path, monkeypatch):
    # To open a device can do something, as with a tape drive or a serial port.
    path = tmp_path / "job.py"
    os.mkfifo(path)
    os.utime(path, (START - 100, START - 100))
    opened = []
    monkeypatch.setattr(report, "open_regular", lambda path, **_more: opened.append(path))
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: [Frame(str(path), 2, "work")]})])
    assert f'File "{path}", line 2, in work' in text_of(b) and opened == []


def test_a_record_that_others_can_have_written_shows_no_source_lines(tmp_path):
    # They could have it name any file that only this user can read.
    path = tmp_path / "private"
    path.write_text("a private line\n")
    os.utime(path, (START - 100, START - 100))
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: [Frame(str(path), 1, "work")]})])
    rec = b.build()
    texts = []
    for rec.mine in (True, False):
        texts.append(render(rec, classify(rec)))
        assert f'    File "{path}", line 1, in work\n' in texts[-1]
    assert ["a private line" in text for text in texts] == [True, False]


@pytest.mark.parametrize(("length", "shown"), [(20, 1000), (2000, 32)])
def test_a_report_shows_no_more_source_lines_than_any_real_one_has(tmp_path, length, shown):
    # A record can name each line of each file on the disk, and one after the other.
    path = tmp_path / "job.py"
    lines = [f"line_{n}()" for n in range(1, 1041)]
    path.write_text("".join(line.ljust(length - 1) + "\n" for line in lines))
    os.utime(path, (START - 100, START - 100))
    b = killed()
    frames = [Frame(str(path), line, "work") for line in range(1, 1041)]
    threads = {tid: frames[tid * 10 : tid * 10 + 10] for tid in range(104)}
    b.py[100] = python(100, [StackSample(START + 10.1, threads)])
    text = text_of(b, all_stacks=True)
    assert sum(f"      {line}\n" in text for line in lines) == shown
    assert text.count(f'File "{path}"') == 1040


def test_stacks_that_were_not_read_are_counted():
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: stack("step")})])
    rec = b.build()
    assert "not read" not in render(rec, classify(rec))
    rec.unread = set(range(200, 207))
    text = render(rec, classify(rec))
    assert "\n  + 7 more whose stacks were not read, because there are too many\n" in text
    rec.py.clear()
    text = render(rec, classify(rec))
    assert "\n  none: there are more in the record than whykilled reads\n" in text


def test_the_text_of_a_crash_is_cut_after_40_lines():
    b = killed()
    frames = [f'  File "/app/a.py", line {n} in f' for n in range(60)]
    crash = ["Fatal Python error: Segmentation fault", "", "Current thread 0x1:", *frames]
    b.faults[100] = "\n".join(crash)
    text = text_of(b)
    assert f"  {frames[36]}\n  ... 23 more lines in fault-100.txt\n" in text
    # How many there are is not known when the file was not read as a whole.
    b.faults[100] = "\n".join([crash[0], "...", *crash[2:]])
    assert f"  {frames[36]}\n  ... more lines in fault-100.txt\n" in text_of(b)
    b.faults[100] = "\n".join(crash[:40])
    assert "more lines in" not in text_of(b)


def test_other_threads_and_processes_are_counted_and_printed_with_all():
    b = killed()
    threads = {1: stack("step", "<module>"), 2: stack("get", "run"), 3: stack("flush", "run")}
    b.py[100] = python(100, [StackSample(START + 10.1, threads)])
    b.py[205] = python(
        205,
        [StackSample(START + 10.0, {1: stack("decode", "<module>", file="/app/worker.py")})],
        argv=["/usr/bin/python3", "/app/worker.py", "--shard", "3"],
    )
    brief = text_of(b)
    assert "    + 2 more threads (loader, writer); --all prints them" in brief
    assert "  + 1 more Python processes left a stack record (pids 205); --all prints them" in brief
    assert "in get" not in brief and "worker.py" not in brief
    full = text_of(b, all_stacks=True)
    assert "  pid 100, thread loader, sampled 0.10 s before the end" in full
    assert "  pid 205 `python3 /app/worker.py --shard 3`, thread MainThread, sampled" in full
    assert 'File "/app/worker.py", line 10, in decode' in full


def test_deep_stacks_and_cut_stacks_say_what_is_left_out():
    deep = stack(*[f"f{i}" for i in range(30)])
    b = killed()
    b.py[100] = python(100, [StackSample(START + 10.1, {1: deep})])
    text = text_of(b)
    assert "    ... 18 outer frames not shown" in text
    assert "in f0" in text and "in f11" in text and "in f12" not in text
    b.py[100] = python(100, [StackSample(START + 10.1, {1: deep[:5]}, cut=frozenset({1}))])
    assert "    ... outer frames not shown" in text_of(b)


def test_a_sample_without_a_stack_does_not_hide_the_stack_before_it():
    # Taken while no thread ran Python code, as when the interpreter starts or ends.
    b = killed()
    empty = StackSample(START + 10.1, {})
    b.py[100] = python(100, [StackSample(START + 9.5, {1: stack("solve", "<module>")}), empty])
    text = flat(text_of(b))
    assert "pid 100, thread MainThread, sampled 0.70 s before the end" in text
    assert "note: no thread was running Python code in the samples after that one." in text
    assert "no sample was taken" not in text
    # Before the first of those, the sampler may have been kept from its work for a while.
    b.py[100].samples[0] = StackSample(START + 7.0, {1: stack("solve", "<module>")})
    text = flat(text_of(b))
    assert "pid 100, thread MainThread, sampled 3.20 s before the end" in text
    assert "note: no sample was taken in the 3.10 s after that one. The sampler needs the" in text
    assert "The samples after that show no thread running Python code." in text
    # That whykilled had no room then is no reason: a write of the sampler that failed would
    # have left its mark before the sample at 10.1 s.
    b.events[-2]["full"] = [START + 6.0, START + 9.9]
    assert "note: no sample was taken in the 3.10 s after that one." in flat(text_of(b))
    b.py[100].no_room = [(START + 7.0, START + 10.1)]
    text = flat(text_of(b))
    assert (
        "note: the disk had no room for a sample in the 3.10 s after that one. The samples" in text
    )
    rec = b.build()
    assert to_json(rec, classify(rec))["stack"]["frames"][-1]["func"] == "solve"
    b.py[100] = python(100, [empty])
    assert "none: no thread was running Python code when the samples were taken" in flat(text_of(b))
    rec = b.build()
    assert to_json(rec, classify(rec))["stack"] is None


def test_an_old_last_sample_is_explained():
    b = killed()
    b.py[100] = python(100, [StackSample(START + 4.0, {1: stack("solve", "<module>")})])
    text = flat(text_of(b))
    assert "sampled 6.20 s before the end" in text
    assert "note: no sample was taken in the last 6.20 s." in text
    assert "one native call probably held it, or several Python threads kept it busy" in text
    assert "Or the process was stalled, was ending or had turned into another program." in text
    # A process that had already exited by itself needs no such note.
    b.py[100].exit_t = START + 4.05
    assert "note:" not in text_of(b)
    # whykilled waits for the command only, and does not see when another process ends.
    b.py[200] = python(200, [StackSample(START + 4.0, {1: stack("solve", "<module>")})])
    text = flat(text_of(b, all_stacks=True))
    assert "no sample was taken in the last 6.20 s. Either this process had ended or had" in text


def test_a_killed_command_that_takes_long_to_end_is_not_blamed_on_a_native_call():
    # Numbers of a real OOM kill: the kernel needed over a second to free 14.5 GiB.
    def report(sampled: float, dying: bool | None) -> str:
        b = RecordBuilder().baseline(host=host(14 * GIB, oom_kill=0))
        for i in range(1, 20):
            b.sample(i * 0.5, mem=i * 700 * MIB, host=host((14 - i * 0.7) * GIB, oom_kill=0))
        more = {} if dying is None else {"dying": dying}
        b.sample(10.0, host=host(33 * MIB, oom_kill=1), took=0.02, **more)
        b.sample(10.5, host=host(8 * GIB, oom_kill=1))
        b.exit(11.12, signal=9).final(host=host(14 * GIB, oom_kill=1))
        b.py[100] = python(100, [StackSample(START + sampled, {1: stack("load", "<module>")})])
        return flat(text_of(b))

    text = report(9.87, dying=True)
    assert "sampled 1.25 s before the end" in text
    assert (
        "note: no sample was taken in the last 1.25 s. For at least 1.10 s of that, the command "
        "had been sent SIGKILL and was ending. The stack shows where the program was just before "
        "that."
    ) in text
    assert "native call" not in text
    # A gap before the kill has another reason, and is counted up to the kill.
    text = report(7.0, dying=True)
    assert "note: no sample was taken in the 3.02 s before the kill showed. The sampler" in text
    # The kernel killed something else, or did not say what: nothing is known about the end.
    for dying in (False, None):
        text = report(9.87, dying=dying)
        assert "note: no sample was taken in the last 1.25 s. The sampler needs the" in text


def test_a_core_dump_explains_a_gap_before_the_end():
    b = RecordBuilder().baseline(host=ROOMY)
    for i in range(1, 60):
        b.sample(i * 0.5, mem=4 * GIB, host=ROOMY)
    b.py[100] = python(100, [StackSample(START + 9.8, {1: stack("crunch", "<module>")})])
    b.py[200] = python(200, [StackSample(START + 9.8, {1: stack("load", "<module>")})])
    core = b.exit(30.0, signal=11, core=True).final(host=ROOMY).events[-3]
    assert core["k"] == "exit"
    command, _, other = flat(text_of(b, all_stacks=True)).partition(" pid 200, ")
    other, _, _ = other.partition(" Last output ")
    assert (
        "note: no sample was taken in the last 20.2 s. The kernel made a core dump before the "
        "process ended, which can take seconds for each GiB of memory. Or one native call held "
        "the interpreter lock before the crash, or several Python threads kept it busy. Or the "
        "process was stalled or had turned into another program. The stack shows"
    ) in command
    assert "core dump" not in other and "Either this process had ended" in other
    core["core"] = False
    text = flat(text_of(b))
    assert "made a core dump" not in text and "so one native call probably held it" in text


def test_stacks_that_are_missing_because_the_disk_was_full():
    old = [StackSample(START + 4.0, {1: stack("step", "<module>")})]
    b = killed()
    b.py[100] = python(100, old, cut=True)
    b.py[200] = python(200, old, cut=True)
    b.py[300] = PyRecord(300, cut=True)  # it could not even write who it was
    b.py[400] = PyRecord(400)  # nothing in its record
    b.py[500] = python(500, [], cut=True)
    text = flat(text_of(b, all_stacks=True))
    assert "note: the disk had no room for a sample in the last 6.20 s. The stack shows" in text
    other = "no sample in the last 6.20 s: this process had ended, or the disk had no room for one."
    assert other in text
    assert "pid 300 none: the disk had no room for its record" in text
    assert "pid 400 none: its record is empty: it was ended as it started, or the disk" in text
    assert "pid 500 none: the disk had no room for one" in text
    assert "interpreter lock" not in text
    # A file system that writes a whole line or nothing: whykilled had no room either.
    for full, told in (((4.5, 10.0), True), ((9.0, 10.0), False), ((4.5, 5.0), False)):
        b = killed()
        b.events[-2]["full"] = [START + t for t in full]
        b.py[100] = python(100, old)
        text = flat(text_of(b))
        assert ("the disk had no room for a sample in the last 6.20 s" in text) == told, full
        assert ("needs the interpreter lock" in text) != told, full


def test_an_old_stack_of_a_process_that_exited_is_explained():
    b = killed()
    b.py[100] = python(100, [StackSample(START + 5.0, {1: stack("step", "<module>")})])
    b.py[100].exit_t = START + 5.5
    assert "note:" not in text_of(b)  # it was sampled until shortly before
    b.py[100].exit_t = START + 9.0
    lock = "note: no sample was taken in the 4.00 s before it exited. The sampler needs"
    assert lock in flat(text_of(b))
    disk = "note: the disk had no room for a sample in the 4.00 s before it exited. The stack"
    # The stack record has no mark of a write that failed, so the sampler did not try: that
    # whykilled itself had no room in that time is no reason.
    b.events[-2]["full"] = [START + 4.0, START + 8.5]
    assert lock in flat(text_of(b))
    # With such a mark there, it is one: whykilled may have had no room only later, or never.
    for full in ([START + 9.5, START + 10.1], None):
        b.events[-2]["full"] = full
        b.py[100].no_room = [(START + 5.0, START + 9.0)]
        text = flat(text_of(b))
        assert disk in text and "interpreter lock" not in text, full
    b.py[100].no_room = [(START + 2.0, START + 5.0)]  # one before that stack is no reason
    assert lock in flat(text_of(b))


def test_a_mark_of_no_room_explains_the_samples_that_are_not_there():
    # After the last stack, only samples of no thread in Python code: one write failed first.
    b = killed()
    empty = [StackSample(START + t, {}) for t in (9.0, 9.1)]
    b.py[100] = python(100, [StackSample(START + 5.0, {1: stack("step")}), *empty])
    b.py[100].no_room = [(START + 5.0, START + 9.0)]
    text = flat(text_of(b))
    assert (
        "note: the disk had no room for a sample in the 4.00 s after that one. The samples" in text
    )
    # Not one whole sample, and an exit mark after a mark of no room.
    b = killed()
    b.py[100] = python(100, [], exit_t=START + 9.0, no_room=[(START, START + 9.0)])
    text = flat(text_of(b))
    assert "none: the disk had no room for a sample in the 9.00 s that it ran." in text
    b.py[100].no_room = []
    assert "none: no sample was taken in the 9.00 s that it ran. The sampler" in flat(text_of(b))


def test_a_late_sample_is_explained():
    late = StackSample(START + 10.1, {1: stack("solve", "<module>")}, lag=3.5)
    b = killed()
    b.py[100] = python(100, [late])
    text = flat(text_of(b))
    assert "note: this sample was taken 3.50 s late" in text
    assert "where the program was when the lock came free" in text
    assert to_json(b.build(), classify(b.build()))["stack"]["late_by"] == 3.5


def going_on() -> RecordBuilder:
    """A run of ten seconds that has not ended: its whykilled is this process."""
    me = os.getpid()
    b = RecordBuilder(supervisor_pid=me, supervisor_start=process_start(me), **pid_space())
    b.baseline(cg=cg(20 * MIB), host=ROOMY)
    return b.sample(9.9, mem=70 * MIB, cg=cg(80 * MIB), host=ROOMY)


def test_a_run_that_goes_on_has_no_end_to_count_from():
    b = going_on().out(7.0, "step 80")
    frames = stack("solve", "<module>")
    b.py[100] = python(100, [StackSample(START + 9.5, {1: frames})])
    b.py[200] = python(200, [])
    rec = b.build()
    d = classify(rec, now=START + 10.0)
    assert d.cause == "running"
    text = render(rec, d, all_stacks=True)
    assert "pid 100, thread MainThread, sampled 0.50 s ago" in text
    assert "Last output (last line 3.00 s ago)" in text
    assert "the end" not in text and "note:" not in text and "it ended" not in text
    facts = to_json(rec, d)["facts"]
    assert facts["ended"] is None and facts["duration"] == 9.9
    assert (facts["read_at"], facts["last_entry"]) == (START + 10.0, START + 9.9)
    assert to_json(rec, d)["stack"]["age"] == 0.5
    # A stack that is old by now has a reason, as it has when the job ends then.
    b.py[100] = python(100, [StackSample(START + 4.0, {1: frames})])
    rec = b.build()
    text = flat(render(rec, classify(rec, now=START + 10.0)))
    assert "sampled 6.00 s ago" in text
    assert "no sample was taken in the last 5.90 s. The sampler needs the interpreter lock" in text


def test_a_run_that_never_started_its_command_has_no_stack_and_no_output_to_miss():
    b = RecordBuilder(stack_interval=0)
    for key in ("started", "stack_interval", "capture"):  # written a moment later
        del b.meta[key]
    text = text_of(b)
    assert "whykilled was stopped before the command was started" in text
    assert "the record has no exit entry" in text and "?" not in text
    assert text.count("  none: the record does not show that the command was started") == 2
    assert "stack sampling was off" not in text and "the command wrote nothing" not in text


def test_a_process_that_ended_before_its_first_sample():
    b = killed()
    b.py[100] = python(100, [])
    b.py[100].started = START + 10.15  # it replaced the program that was started first
    text = text_of(b)
    assert "  pid 100\n    none: it ended before the first sample (one every 0.1 s)\n" in text
    assert to_json(b.build(), classify(b.build()))["stack"] is None


def test_a_process_without_a_sample_is_explained_by_how_long_it_ran():
    b = killed()
    b.py[100] = python(100, [])
    text = flat(text_of(b))
    assert "none: no sample was taken in the 10.2 s that it ran." in text
    assert "so one native call probably held it, or several Python threads" in text
    # Of another process only an exit that the interpreter itself noted is known.
    b.py[200] = python(200, [])
    b.py[300] = python(300, [], exit_t=START + 0.05)
    b.py[400] = python(400, [], exit_t=START + 5.0)
    text = flat(text_of(b, all_stacks=True))
    assert "pid 200 none: no sample was taken (the first one is due 0.1 s after the start)" in text
    assert "pid 300 none: it ended before the first sample (one every 0.1 s)" in text
    assert "pid 400 none: no sample was taken in the 5.00 s that it ran." in text


@pytest.mark.parametrize(
    "reason, words",
    [
        ("no-gil", "this Python runs without the GIL"),
        ("interpreters", "the process had more than one interpreter"),
        ("profiler", "a profiler such as cProfile was on. Since Python 3.12 that gets the calls"),
        ("closed", "the program closed every open file for the second time"),
        ("no-thread", "the system refused one more thread, which the sampler needs"),
    ],
)
def test_a_process_whose_stacks_ended_early_says_why(reason, words):
    b = killed()
    last = StackSample(START + 4.0, {1: stack("solve", "<module>")})
    b.py[100] = python(100, [last], blind=(START + 4.1, reason))
    text = flat(text_of(b))
    assert f"note: no stack was taken after that: {words}" in text
    assert "no sample was taken in the last" not in text
    assert to_json(b.build(), classify(b.build()))["no_stack_because"].startswith(words)
    # The record has when a profile was on, and not when it ended.
    assert ("a native call that came right after it" in text) is (reason == "profiler")
    b.py[100] = python(100, [], blind=(START, reason))
    assert f"none: {words}" in flat(text_of(b))


def test_no_python_process_in_the_record():
    text = text_of(killed())
    assert "Last Python stack\n  none: no Python process loaded the hook." in text
    assert "It loads through PYTHONPATH. Interpreters started with -I, -E or -S" in flat(text)
    text = flat(text_of(killed(RecordBuilder(hook="/opt/whykilled/_hook"))))
    assert "It loads through PYTHONPATH from /opt/whykilled/_hook. Interpreters" in text
    assert "neither are those in a container that does not have this folder" in text
    off = text_of(killed(RecordBuilder(stack_interval=0)))
    assert "  none: stack sampling was off for this run" in off


def test_the_stack_of_the_command_leads_and_a_wrapper_falls_back_to_its_first_python():
    b = killed()
    b.py[300] = python(300, [StackSample(START + 9.0, {1: stack("late", "<module>")})])
    b.py[200] = python(200, [StackSample(START + 9.0, {1: stack("early", "<module>")})])
    b.py[300].started = START + 2.0
    b.py[200].started = START + 1.0
    assert pick_python(b.build()).pid == 200  # the command (pid 100) is not Python
    b.py[100] = python(100, [])
    assert pick_python(b.build()).pid == 100


def test_output_sections():
    b = killed()
    for i in range(40):
        b.out(1.0 + i * 0.1, f"line {i}", "t")
    b.out(9.0, "x" * 500, "t")
    text = text_of(b, lines=5)
    assert "Last output (last line 1.20 s before the end)" in text
    assert "  | line 36" in text and "  | line 35" not in text
    assert "  | " + "x" * 197 + "..." in text
    assert "Last output\n  the command wrote nothing" in text_of(killed())
    silent = killed(RecordBuilder(capture={"stdout": "inherit", "stderr": "inherit"}))
    assert "Last output\n  not recorded: the run used --no-capture" in text_of(silent)
    assert "Last output" not in text_of(killed(), output=False)
    footer = text_of(killed(), output=False, footer=True)
    assert footer.endswith("prints this report again; add `--lines N` for more output.\n")


def test_lines_zero_keeps_the_section_titles_and_prints_no_lines():
    b = killed()
    b.out(9.0, "last words", "t")
    text = text_of(b, lines=0)
    assert "Last output (last line 1.20 s before the end)" in text
    assert "last words" not in text
    rec = b.build()
    assert to_json(rec, classify(rec), lines=0)["output"] == {"output": []}
    assert to_json(rec, classify(rec), lines=1)["output"] == {"output": ["last words"]}


def test_control_characters_in_the_command_are_shown_escaped():
    b = killed(RecordBuilder(argv=("python", "-c", "print(1)\nprint(2)", "\x1b[2J")))
    first = text_of(b).splitlines()[0]
    assert first.startswith("whykilled: `python -c ")
    assert "\\n" in first and "\\x1b[2J" in first
    assert not any(ord(c) < 32 or 127 <= ord(c) < 160 for c in first)


def test_a_job_that_outlived_whykilled_is_an_outcome_and_not_a_cause():
    calm = {"total": 16 * GIB, "pressure": 1, "free_pct": 61}
    b = RecordBuilder(platform="darwin").baseline(host=calm)
    for i in range(1, 11):
        b.sample(i * 0.5, mem=40 * MIB, host=calm)
    later = [StackSample(START + t, {1: stack("train")}) for t in (1.0, 12.0, 95.0)]
    b.py[b.child_pid] = python(b.child_pid, later)
    text = text_of(b)
    assert "\nOutcome: whykilled was stopped, but the job ran on  [confidence: high]" in text


def test_the_cause_line_says_likely_only_for_kills():
    drained = host(300 * MIB, swap_total=2 * GIB, swap_free=20 * MIB)
    b = RecordBuilder().baseline(cg=cg(20 * MIB, None), host=ROOMY)
    b.sample(9.9, mem=11 * GIB, cg=cg(11 * GIB, None), host=drained)
    b.exit(10.2, signal=9).final(cg=cg(30 * MIB, None), host=ROOMY)
    assert "Likely cause: SIGKILL sent by a process while memory was running out" in text_of(b)

    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.exit(3.0, signal=15).final(cg=cg(30 * MIB), host=ROOMY)
    assert "\nCause: ended by SIGTERM, a request to stop  [confidence: high]" in text_of(b)

    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.signal(2.7).exit(3.0, code=0).final(cg=cg(30 * MIB), host=ROOMY)
    assert "\nCause: stopped on request (SIGTERM)  [confidence: high]" in text_of(b)

    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.exit(3.0, signal=11).final(cg=cg(30 * MIB), host=ROOMY)
    b.faults[100] = "Fatal Python error: Segmentation fault\n\nCurrent thread 0x01 (most recent)"
    text = text_of(b)
    assert "\nCause: crash in native code (SIGSEGV)  [confidence: high]" in text
    assert "Python stack at the crash, written by faulthandler (pid 100)" in text
    assert "  Fatal Python error: Segmentation fault" in text

    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.exit(3.0, code=3).final(cg=cg(30 * MIB), host=ROOMY)
    text = text_of(b)
    assert "\nOutcome: exited by itself with an error code\n" in text and "confidence" not in text
    rec = b.build()
    assert one_line(rec, classify(rec)) == (
        "whykilled: `python train.py` exited with code 3 after 3.00 s. Nothing killed it. "
        "`whykilled why` shows its last stack and output.\n"
    )


def test_the_line_at_the_end_of_a_run_that_was_stopped_names_the_request():
    for code in (0, 143):
        b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
        b.signal(2.7).exit(3.0, code=code).final(cg=cg(30 * MIB), host=ROOMY)
        rec = b.build()
        assert one_line(rec, classify(rec)) == (
            f"whykilled: `python train.py` exited with code {code} after 3.00 s, 0.30 s after "
            "SIGTERM asked it to stop. `whykilled why` shows its last stack and output.\n"
        )
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    rec = b.exit(3.0, code=0).final(cg=cg(30 * MIB), host=ROOMY).build()
    assert one_line(rec, classify(rec)) == ""
    # The job answered the signal and failed later by itself.
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY).signal(2.7, "SIGHUP")
    b.out(9.0, "Traceback (most recent call last):").out(9.0, "ValueError: bad row in table 7")
    rec = b.exit(9.1, code=1).final(cg=cg(30 * MIB), host=ROOMY).build()
    assert one_line(rec, classify(rec)) == (
        "whykilled: `python train.py` exited with code 1 after 9.10 s. Nothing killed it, but "
        "SIGHUP had asked it to stop 6.40 s before. `whykilled why` shows its last stack and "
        "output.\n"
    )


def test_what_came_after_the_end_is_not_called_before_it():
    # A process that the command left in the background can print and run on.
    b = killed()
    b.py[200] = python(200, [StackSample(START + 12.2, {1: stack("serve", "<module>")})])
    b.out(11.2, "still here", "o")
    text = text_of(b)
    assert "pid 200, thread MainThread, sampled 2.00 s after the end" in text
    assert "Last stdout (last line 1.00 s after the end)" in text
    rec = b.build()
    assert to_json(rec, classify(rec))["stack"]["age"] == -2.0


def test_a_clean_exit_prints_no_stack_and_no_output():
    b = RecordBuilder().baseline(cg=cg(20 * MIB), host=ROOMY)
    b.exit(3.0, code=0).final(cg=cg(30 * MIB), host=ROOMY)
    b.py[100] = python(100, [StackSample(START + 2.9, {1: stack("<module>")})])
    b.out(1.0, "done", "o")
    text = text_of(b)
    assert "Outcome: exited normally" in text
    assert "Last Python stack" not in text and "Last stdout" not in text


def test_long_evidence_lines_wrap_under_their_bullet():
    text = text_of(killed())
    assert all(len(line) <= 100 for line in text.splitlines())
    wrapped = [line for line in text.splitlines() if line.startswith("    ") and line.strip()]
    assert wrapped  # continuation lines are indented past the "  - "


def test_json_report_has_the_same_content():
    b = killed()
    b.py[100] = python(
        100,
        [StackSample(START + 10.1, {1: stack("step", "<module>")})],
        argv=["python", "train.py"],
    )
    b.out(9.9, "epoch 3", "o").out(10.0, "warning", "e").out(10.0, "both", "t")
    rec = b.build()
    report = to_json(rec, classify(rec), lines=5)
    assert report["cause"] == "sigkill" and report["confidence"] == "high"
    assert report["title"] == "SIGKILL sent by a process, with no memory pressure"
    assert report["command"] == ["python", "train.py"] and report["run"] == "run"
    assert report["facts"]["signal"] == "SIGKILL" and report["facts"]["duration"] == 10.2
    assert report["stack"] == {
        "pid": 100,
        "argv": ["python", "train.py"],
        "thread": "MainThread",
        "sampled_at": START + 10.1,
        "late_by": 0.0,
        "age": 0.1,
        "frames": [
            {"file": "/app/train.py", "line": 11, "func": "<module>"},
            {"file": "/app/train.py", "line": 10, "func": "step"},
        ],
    }
    assert report["output"] == {"stdout": ["epoch 3"], "stderr": ["warning"], "output": ["both"]}
    assert report["evidence"] and report["not_observable"] and report["check_next"]
    assert report["crash_tracebacks"] == {}
