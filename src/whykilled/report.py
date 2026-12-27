"""Render a diagnosis and the record behind it as text or as JSON."""

from __future__ import annotations

import io
import itertools
import os
import stat
import textwrap
import tokenize

from .classify import Diagnosis
from .record import LEFT_OUT, Frame, PyRecord, Record, clean_text, open_regular, read_start
from .text import fmt_command, fmt_day, fmt_secs, visible

WIDTH = 100
SOURCE_LINES = 1000  # at most in a report,
SOURCE_MOST = 2 << 20  # from files of so many bytes at most,
SOURCES_MOST = 64 << 20  # and of so many in all, where a file counts again for each line of it
KILL_CAUSES = (
    "oom-cgroup",
    "oom-host",
    "oom-unattributed",
    "term-then-kill",
    "cpu-limit",
    "sigkill",
    "pressure-kill",
    "vanished",
    "unknown",
)
STREAM_TITLES = (("t", "Last output"), ("e", "Last stderr"), ("o", "Last stdout"))


def _wrap(prefix: str, text: str) -> list[str]:
    return textwrap.wrap(
        text,
        WIDTH,
        initial_indent=prefix,
        subsequent_indent=" " * len(prefix),
        break_long_words=False,
        break_on_hyphens=False,
    ) or [prefix.rstrip()]


NO_STACKS = {
    "no-gil": "this Python runs without the GIL, and the stacks of threads that are running "
    "cannot be read safely there",
    "interpreters": "the process had more than one interpreter, or on Python 3.12 the module "
    "that makes them, and before Python 3.15 stacks cannot be read safely then",
    "profiler": "a profiler such as cProfile was on. Since Python 3.12 that gets the calls of "
    "every thread, and the sampler's own would make its numbers wrong. If the profile ended "
    "before the process did, a native call that came right after it probably held the "
    "interpreter lock, which the sampler needs",
    "closed": "the program closed every open file for the second time, the files for the "
    "stacks among them",
    "no-thread": "the system refused one more thread, which the sampler needs. That happens at a "
    "limit on processes and threads, such as `ulimit -u` or pids.max of a cgroup",
}


def _why_blind(py: PyRecord | None) -> str | None:
    """Why the hook of this process had stopped taking stacks, if it had."""
    if py is None or py.blind is None:
        return None
    return NO_STACKS.get(py.blind[1], py.blind[1])


def pick_python(rec: Record) -> PyRecord | None:
    """The Python process whose stack the report leads with."""
    if not rec.py:
        return None
    child = rec.child_pid
    if child in rec.py:
        return rec.py[child]
    sampled = [r for r in rec.py.values() if r.samples] or list(rec.py.values())
    return min(sampled, key=lambda r: r.started or 0.0)


class _Sources:
    """The source lines for the stacks of one report, if the files did not change after the run
    began.

    The names of the files come from the record, and can be those of anything. Out of the record
    of another user, they would have a report that others get to see show lines of files that
    only this user can read. So there are no source lines for such a record.
    """

    def __init__(self, rec: Record) -> None:
        self.started = rec.started
        self.left = SOURCES_MOST if rec.mine else -1
        self.lines: dict[tuple[str, int], str] = {}

    def line(self, frame: Frame) -> str:
        """The start of the line that a frame is at, or nothing."""
        key = frame.file, frame.line
        if key not in self.lines and len(self.lines) < SOURCE_LINES:
            try:
                self.lines[key] = clean_text(self._read(*key).strip())
            except (OSError, ValueError, SyntaxError, LookupError):  # no text, or no name
                self.lines[key] = ""
        return self.lines.get(key, "")

    def _read(self, path: str, number: int) -> str:
        if self.left < 0:
            return ""
        st = os.stat(path)
        if self.started is not None and st.st_mtime > self.started:
            return ""
        if not stat.S_ISREG(st.st_mode):  # to open a device can already set it off
            return ""
        if st.st_size > min(SOURCE_MOST, self.left):
            return ""
        self.left -= st.st_size
        data = read_start(open_regular(path, links=True), SOURCE_MOST)
        lines = data.splitlines()
        if not 0 < number <= len(lines):
            return ""
        encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
        start = lines[number - 1].strip()[:800]  # which is enough for 200 characters
        text = start.decode(encoding, "replace")
        return text if len(text) <= 200 else text[:197] + "..."


def _stack_lines(frames: list[Frame], cut: bool, sources: _Sources, limit: int) -> list[str]:
    shown = frames[:limit]
    hidden = len(frames) - len(shown)
    lines = []
    if hidden or cut:
        count = f"{hidden} " if hidden and not cut else ""
        lines.append(f"    ... {count}outer frames not shown")
    for frame in reversed(shown):
        file, func = visible(frame.file), visible(frame.func)
        lines.append(f'    File "{file}", line {frame.line}, in {func}')
        source = sources.line(frame)
        if source:
            lines.append(f"      {source}")
    return lines


def _age(diag: Diagnosis, t: float) -> str:
    """How long ago this was, counted from the end of the command. It can also come after
    that, because other processes of the job can run on. A run that goes on has no end, and
    then it is counted from now."""
    end = diag.facts.get("ended")
    if end is None:
        now = diag.facts.get("read_at")
        return "" if now is None else f"{fmt_secs(max(0.0, now - t))} ago"
    if t > end + 0.05:
        return f"{fmt_secs(t - end)} after the end"
    return f"{fmt_secs(max(0.0, end - t))} before the end"


def _no_room(rec: Record, since: float | None, until: float | None) -> bool:
    """Did whykilled find no room for its own samples from about `since` to about `until`?
    Stacks go to the same disk."""
    if rec.full is None or since is None or until is None:
        return False
    slack = 1.0 + 2.0 * float(rec.meta.get("interval") or 0.5)
    return rec.full[0] <= since + slack and rec.full[1] >= until - slack


def _failed(py: PyRecord, since: float | None, until: float | None) -> bool:
    """Does the stack record mark a write that found no room between these times?"""
    if since is None or until is None:
        return False
    return any((after is None or after < until) and then > since for after, then in py.no_room)


def _silence(
    rec: Record,
    py: PyRecord,
    span: tuple[float | None, float | None],
    when: str,
    torn: bool = False,
    alive: bool | None = None,
    last: bool = False,
    dumped: bool = False,
) -> str:
    """That there is no sample in this span, and what can have kept the sampler from one.

    `torn`: the stack record ends where the disk had no room. `alive`: the process ran to the
    end of the span. Only the command is known to, unless something came from it later.
    `last`: nothing of the stack record comes after the span. A write that found no room
    leaves its mark at the start of the next one, so only then do whykilled's own writes
    have to tell. And only then may Python have been gone: the kernel takes a while to end a
    process with much memory, and os.exec() turns it into another program. `dumped`: the
    kernel made a core dump of it at its end.
    """
    alive = py.pid == rec.child_pid if alive is None else alive
    if torn or _failed(py, *span) or (last and _no_room(rec, *span)):
        if alive:
            return f"the disk had no room for a sample {when}."
        return (
            f"there is no sample {when}: this process had ended, or the disk had no room for one."
        )
    lock = "The sampler needs the interpreter lock, so one native call probably held it"
    busy = "or several Python threads kept it busy"
    if not alive:  # whykilled waits for the command only, and does not see another one's end
        why = (
            "Either this process had ended or had turned into another program, or one native "
            f"call held the interpreter lock, which the sampler needs, {busy}, or the process "
            "was stalled."
        )
    elif dumped:
        why = (
            "The kernel made a core dump before the process ended, which can take seconds for "
            "each GiB of memory. Or one native call held the interpreter lock before the crash, "
            f"{busy}. Or the process was stalled or had turned into another program."
        )
    elif last:
        why = (
            f"{lock}, {busy}. Or the process was stalled, was ending or had turned into "
            "another program."
        )
    else:
        why = f"{lock}, {busy}, or the process was stalled."
    return f"no sample was taken {when}. {why}"


def _killed_by(rec: Record, py: PyRecord) -> float | None:
    """By when this process had been sent SIGKILL, where a sample shows that it had been. Only
    the command itself is looked at, and only when an OOM kill has just been counted."""
    if py.pid != rec.child_pid:
        return None
    return next((s["t"] + s.get("took", 0.0) for s in rec.samples if s.get("dying")), None)


def _why_no_sample(rec: Record, py: PyRecord, end: float | None) -> str:
    if py.samples:
        return "no thread was running Python code when the samples were taken"
    interval = float(py.interval or rec.meta.get("stack_interval") or 0.1)
    if py.started is None:  # not even the first line of its record is there
        if py.cut:
            return "the disk had no room for its record"
        return "its record is empty: it was ended as it started, or the disk had no room for it"
    if py.cut:
        return "the disk had no room for one"
    ended = end if py.exit_t is None and py.pid == rec.child_pid else py.exit_t
    if ended is None or py.started is None:
        return f"no sample was taken (the first one is due {interval} s after the start)"
    lived = ended - py.started
    if lived <= max(1.0, 10 * interval):
        return f"it ended before the first sample (one every {interval} s)"
    when = f"in the {fmt_secs(lived)} that it ran"
    return _silence(rec, py, (py.started, ended), when, alive=True, last=py.exit_t is None)


def _process_block(
    rec: Record, diag: Diagnosis, py: PyRecord, sources: _Sources, all_threads: bool, limit: int
) -> list[str]:
    end = diag.facts.get("ended")
    last_entry = diag.facts.get("last_entry") if end is None else end
    sample = py.last
    title = f"pid {py.pid}"
    if py.argv and py.pid != rec.child_pid:
        argv = [os.path.basename(py.argv[0]), *py.argv[1:]]
        title += f" `{fmt_command(argv, 60)}`"
    blind = _why_blind(py)
    if sample is None:
        return [f"  {title}", *_wrap("    none: ", blind or _why_no_sample(rec, py, end))]
    tids = list(sample.threads)
    main = tids[0]
    lines = []
    for tid in tids if all_threads else [main]:
        name = visible(py.names.get(tid, "?"))
        age = _age(diag, sample.t)
        lines.append(f"  {title}, thread {name}{age and f', sampled {age}'}")
        lines.extend(_stack_lines(sample.threads[tid], tid in sample.cut, sources, limit))
    if not all_threads and len(tids) > 1:
        names = ", ".join(visible(py.names.get(tid, "?")) for tid in tids[1:6])
        more = "" if len(tids) <= 6 else ", ..."
        lines.append(f"    + {len(tids) - 1} more threads ({names}{more}); --all prints them")
    interval = float(py.interval or 0.1)
    quiet = max(1.0, 10 * interval)  # seconds without a sample that need a word
    # The first of the samples after that one, which show no thread in Python code. Its time can
    # be an earlier one, because a clock can be set back.
    later = list(itertools.takewhile(lambda s: not s.threads, reversed(py.samples)))[-1:]
    if blind:
        lines.extend(_wrap("    note: ", f"no stack was taken after that: {blind}."))
    elif later:
        reason = "no thread was running Python code in the samples after that one."
        gap = later[0].t - sample.t
        if gap > quiet:
            when = f"in the {fmt_secs(gap)} after that one"
            reason = (
                f"{_silence(rec, py, (sample.t, later[0].t), when, alive=True)} The samples "
                "after that show no thread running Python code."
            )
        lines.extend(_wrap("    note: ", reason))
    elif py.exit_t is not None and py.exit_t - sample.t > quiet:
        when = f"in the {fmt_secs(py.exit_t - sample.t)} before it exited"
        lines.extend(
            _wrap(
                "    note: ",
                f"{_silence(rec, py, (sample.t, py.exit_t), when, alive=True)} The stack shows "
                "where the program was before that.",
            )
        )
    elif py.exit_t is None and last_entry is not None and last_entry - sample.t > quiet:
        when = f"in the last {fmt_secs(last_entry - sample.t)}"
        killed = _killed_by(rec, py)
        if killed is None:
            dumped = py.pid == rec.child_pid and bool((rec.exit or {}).get("core"))
            span = (sample.t, last_entry)
            silence = _silence(rec, py, span, when, torn=py.cut, last=True, dumped=dumped)
        elif killed - sample.t > quiet:
            when = f"in the {fmt_secs(killed - sample.t)} before the kill showed"
            silence = _silence(rec, py, (sample.t, killed), when, torn=py.cut, last=True)
        else:
            silence = (
                f"no sample was taken {when}. For at least {fmt_secs(last_entry - killed)} of "
                "that, the command had been sent SIGKILL and was ending."
            )
        lines.extend(
            _wrap(
                "    note: ",
                f"{silence} The stack shows where the program was just before that.",
            )
        )
    elif sample.lag >= max(0.2, 2 * interval):
        lines.extend(
            _wrap(
                "    note: ",
                f"this sample was taken {fmt_secs(sample.lag)} late, because native code held "
                "the interpreter lock or the process was not scheduled. The line shown is "
                "where the program was when the lock came free, which is at or shortly after "
                "the native call that held it.",
            )
        )
    return lines


NOT_STARTED = "the record does not show that the command was started"


def _python_section(rec: Record, diag: Diagnosis, all_stacks: bool, limit: int) -> list[str]:
    py = pick_python(rec)
    if py is None:
        if rec.child_pid is None:
            reason = NOT_STARTED
        elif rec.unread:
            reason = "there are more in the record than whykilled reads"
        elif rec.meta.get("no_hook") == "colon":
            reason = (
                "the path of the record had a colon in it. The hook that takes the stacks loads "
                "through PYTHONPATH, which cannot hold such a path"
            )
        elif not rec.meta.get("stack_interval"):
            reason = "stack sampling was off for this run"
        else:
            place = rec.meta.get("hook")
            reason = (
                "no Python process loaded the hook. It loads through PYTHONPATH"
                f"{place and f' from {place}' or ''}. Interpreters started with -I, -E or -S and "
                "frozen applications are not sampled, and neither are those in a container that "
                "does not have this folder"
            )
        return ["Last Python stack", *_wrap("  none: ", reason)]
    lines = ["Last Python stack (most recent call last)"]
    sources = _Sources(rec)
    lines.extend(_process_block(rec, diag, py, sources, all_stacks, limit))
    others = [r for pid, r in sorted(rec.py.items()) if pid != py.pid]
    if others and all_stacks:
        for other in others:
            lines.extend(_process_block(rec, diag, other, sources, True, limit))
    elif others:
        pids = ", ".join(str(r.pid) for r in others[:8])
        more = "" if len(others) <= 8 else ", ..."
        lines.append(
            f"  + {len(others)} more Python processes left a stack record "
            f"(pids {pids}{more}); --all prints them"
        )
    if rec.unread:
        lines.append(
            f"  + {len(rec.unread)} more whose stacks were not read, because there are too many"
        )
    return lines


def _fault_section(rec: Record) -> list[str]:
    lines: list[str] = []
    for pid, text in sorted(rec.faults.items()):
        lines.append(f"Python stack at the crash, written by faulthandler (pid {pid})")
        body = text.splitlines()
        lines.extend(f"  {line}" for line in body[:40])
        if len(body) > 40:
            count = "" if body[1] == LEFT_OUT.decode() else f"{len(body) - 40} "
            lines.append(f"  ... {count}more lines in fault-{pid}.txt")
    return lines


def _output_section(rec: Record, diag: Diagnosis, count: int) -> list[str]:
    lines: list[str] = []
    for tag, title in STREAM_TITLES:
        stream = rec.output.get(tag) or []
        if not stream:
            continue
        age = _age(diag, stream[-1].t) if stream[-1].t else ""
        if lines:
            lines.append("")
        lines.append(f"{title}{age and f' (last line {age})'}")
        for line in stream[len(stream) - count :] if count > 0 else []:
            text = line.text if len(line.text) <= 200 else line.text[:197] + "..."
            lines.append(f"  | {text}")
    if not lines:
        capture = rec.meta.get("capture") or {}
        if capture and all(mode == "inherit" for mode in capture.values()):
            return ["Last output", "  not recorded: the run used --no-capture"]
        if rec.child_pid is None:
            return ["Last output", f"  none: {NOT_STARTED}"]
        return ["Last output", "  the command wrote nothing"]
    return lines


def _cause_label(diag: Diagnosis) -> str:
    if diag.cause in KILL_CAUSES:
        return "Likely cause"
    if diag.cause in ("sigterm", "stopped", "signal", "crash"):
        return "Cause"
    return "Outcome"


def render(
    rec: Record,
    diag: Diagnosis,
    output: bool = True,
    footer: bool = False,
    all_stacks: bool = False,
    lines: int = 15,
    frames: int = 12,
) -> str:
    out = [f"whykilled: {diag.headline}", ""]
    label = _cause_label(diag)
    confidence = f"  [confidence: {diag.confidence}]" if diag.confidence else ""
    out.append(f"{label}: {diag.title}{confidence}")
    out.extend(_wrap("  ", diag.summary))
    if diag.evidence:
        out += ["", "Evidence"]
        for item in diag.evidence:
            out.extend(_wrap("  - ", item))
    if diag.cause != "ok":
        out.append("")
        out.extend(_python_section(rec, diag, all_stacks, frames))
        fault = _fault_section(rec)
        if fault:
            out.append("")
            out.extend(fault)
        if output:
            out.append("")
            out.extend(_output_section(rec, diag, lines))
    if diag.unseen:
        out += ["", "Not observable"]
        for item in diag.unseen:
            out.extend(_wrap("  - ", item))
    if diag.checks:
        out += ["", "Check next"]
        for item in diag.checks:
            out.extend(_wrap("  - ", item))
    out += ["", f"Record: {rec.path}"]
    if footer:
        out.append("`whykilled why` prints this report again; add `--lines N` for more output.")
    return "\n".join(out) + "\n"


def one_line(rec: Record, diag: Diagnosis) -> str:
    """What the end of a run says about a command that left by itself."""
    if diag.cause == "ok":
        return ""
    if diag.cause == "stopped":
        gap, name = fmt_secs(diag.facts.get("grace")), diag.facts.get("stop_signal")
        what = f", {gap} after {name} asked it to stop."
    elif "stop_signal" in diag.facts:
        gap, name = fmt_secs(diag.facts.get("grace")), diag.facts.get("stop_signal")
        what = f". Nothing killed it, but {name} had asked it to stop {gap} before."
    else:
        what = ". Nothing killed it."
    return f"whykilled: {diag.headline}{what} `whykilled why` shows its last stack and output.\n"


def to_json(rec: Record, diag: Diagnosis, lines: int = 15) -> dict:
    """The same content as the text report, for scripts."""
    end = diag.facts.get("ended") or diag.facts.get("read_at")  # or now, while the run goes on
    stack = None
    py = pick_python(rec)
    sample = py.last if py is not None else None
    if py is not None and sample is not None:
        tid = next(iter(sample.threads))
        stack = {
            "pid": py.pid,
            "argv": py.argv,
            "thread": py.names.get(tid, "?"),
            "sampled_at": sample.t,
            "late_by": sample.lag,
            "age": None if end is None else round(end - sample.t, 3),  # below 0: after it
            "frames": [
                {"file": f.file, "line": f.line, "func": f.func}
                for f in reversed(sample.threads[tid])
            ],
        }
    names = {"t": "output", "e": "stderr", "o": "stdout"}
    return {
        "run": rec.path.name,
        "record": str(rec.path),
        "command": rec.meta.get("argv"),
        "started": fmt_day(rec.started),
        "cause": diag.cause,
        "title": diag.title,
        "confidence": diag.confidence,
        "headline": diag.headline,
        "summary": diag.summary,
        "evidence": diag.evidence,
        "not_observable": diag.unseen,
        "check_next": diag.checks,
        "facts": diag.facts,
        "stack": stack,
        "no_stack_because": _why_blind(py),
        "crash_tracebacks": {str(pid): text for pid, text in rec.faults.items()},
        "output": {
            names.get(tag, tag): [line.text for line in stream[len(stream) - lines :]]
            if lines > 0
            else []
            for tag, stream in rec.output.items()
        },
    }
