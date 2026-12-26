"""Command line: `whykilled run`, `whykilled why`, `whykilled list`."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import time
from pathlib import Path

from . import __version__
from .classify import Diagnosis, classify
from .record import (
    RUNS,
    AmbiguousRun,
    Record,
    base_dir,
    find_run,
    list_runs,
    load_record,
    locked_runs,
    may_read,
)
from .report import render, to_json
from .text import fmt_command, fmt_day, fmt_secs, visible

MIN_INTERVAL, MAX_INTERVAL = 0.05, 3600.0  # memory samples: never a busy loop, never none
MIN_STACK_INTERVAL = 0.001
PATIENCE = 10.0  # seconds that `why` waits at most to see whether a run goes on
SHOWN_IDS = 5  # run ids that `why` lists when a prefix fits more than one

EPILOG = """\
examples:
  whykilled run -- python train.py     run a job and explain its death if it is killed
  whykilled why                        print the report for the most recent run again
  whykilled list                       list the recorded runs

Records are kept under ~/.local/state/whykilled. Set WHYKILLED_DIR or pass --dir to move
them, for example onto a volume that outlives the container.
"""
DIR_HELP = (
    "where records are kept (default: $WHYKILLED_DIR, else whykilled in $XDG_STATE_HOME or "
    "~/.local/state)"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="whykilled",
        description="Explain why a job died with `Killed` or exit code 137.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"whykilled {__version__}")
    sub = parser.add_subparsers(dest="action", metavar="{run,why,list}")

    run = sub.add_parser(
        "run",
        help="run a command and record what explains its end",
        description="Run a command under the supervisor. The exit code is the command's own, "
        "or 128 plus the signal number when a signal ended it. After Ctrl-C whykilled ends by "
        "SIGINT as the command did, which stops a script or a loop around it too. The exit "
        "code is 125 when the command exited with 0 but a part of its output could not be "
        "written. Pagers, an interactive bash and many programs that fill the screen need "
        "--no-capture.",
    )
    run.add_argument("--dir", help=DIR_HELP)
    run.add_argument(
        "--interval",
        type=float,
        default=0.5,
        metavar="SEC",
        help="seconds between memory samples, 0.05 to 3600 (default: 0.5)",
    )
    run.add_argument(
        "--stack-interval",
        type=float,
        default=0.1,
        metavar="SEC",
        help="seconds between Python stack samples inside the job, 0.001 to 3600; "
        "0 turns them off (default: 0.1)",
    )
    run.add_argument(
        "--no-capture",
        action="store_true",
        help="leave stdout and stderr alone; the report then has no output lines",
    )
    run.add_argument(
        "--keep-buffering",
        action="store_true",
        help="do not make a piped Python stdout line-buffered",
    )
    run.add_argument(
        "--no-faulthandler",
        action="store_true",
        help="do not point faulthandler at the record",
    )
    run.add_argument("--no-gpu", action="store_true", help="do not start nvidia-smi")
    run.add_argument(
        "--cgroup-dir",
        metavar="PATH",
        help="read memory files from this cgroup directory in place of the detected one",
    )
    run.add_argument(
        "--keep", type=int, default=20, metavar="N", help="recorded runs to keep (default: 20)"
    )
    run.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="print no report at the end, only a line when output was lost",
    )
    run.add_argument("cmd", nargs=argparse.REMAINDER, metavar="-- command [args...]")

    why = sub.add_parser("why", help="explain how a recorded run ended (default: the most recent)")
    why.add_argument("run", nargs="?", help="run id, a unique prefix of one, or a record directory")
    why.add_argument("--dir", help=DIR_HELP)
    why.add_argument("--json", action="store_true", help="print the report as JSON")
    why.add_argument(
        "--all", action="store_true", help="print every thread and every Python process"
    )
    why.add_argument(
        "--lines", type=int, default=15, metavar="N", help="output lines to show (default: 15)"
    )

    ls = sub.add_parser("list", help="list recorded runs")
    ls.add_argument("--dir", help=DIR_HELP)
    return parser


def _end_by_interrupt() -> int:
    """End by SIGINT, as other programs do after Ctrl-C.

    A shell looks at that. When the program it waited for was ended by SIGINT, it ends the
    script or the loop around it as well. After an exit code of 130 it goes on, because the
    program has then dealt with Ctrl-C itself. Process 1 of a container cannot end by a
    signal of its own, and leaves with that code.
    """
    for stream in (sys.stdout, sys.stderr):
        with contextlib.suppress(OSError, ValueError, AttributeError):
            stream.flush()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})  # it can have been at the start
    os.kill(os.getpid(), signal.SIGINT)
    return 128 + signal.SIGINT


def _run(args: argparse.Namespace, title: list[str]) -> int:
    from .supervisor import Options, Supervisor

    command = list(args.cmd)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        print("whykilled run: give the command to run after `--`", file=sys.stderr)
        return 2
    if not math.isfinite(args.interval) or not MIN_INTERVAL <= args.interval <= MAX_INTERVAL:
        print(
            f"whykilled run: --interval must be between {MIN_INTERVAL} and {MAX_INTERVAL:.0f} "
            "seconds",
            file=sys.stderr,
        )
        return 2
    stack = args.stack_interval
    if not math.isfinite(stack) or stack < 0 or 0 < stack < MIN_STACK_INTERVAL or stack > 3600:
        print(
            f"whykilled run: --stack-interval must be 0 (off), or between {MIN_STACK_INTERVAL} "
            "and 3600 seconds",
            file=sys.stderr,
        )
        return 2
    if args.keep < 1:
        print("whykilled run: --keep must be at least 1", file=sys.stderr)
        return 2
    options = Options(
        argv=command,
        dir=args.dir,
        interval=args.interval,
        stack_interval=stack,
        capture=not args.no_capture,
        line_buffer=not args.keep_buffering,
        faulthandler=not args.no_faulthandler,
        gpu=not args.no_gpu,
        cgroup_dir=args.cgroup_dir,
        quiet=args.quiet,
        keep=args.keep,
        title=title,
        leaving=bool(title),
    )
    supervisor = Supervisor(options)
    code = supervisor.run()
    return _end_by_interrupt() if supervisor.interrupted else code


def _unreadable(path: object, exc: BaseException) -> str:
    detail = f"{type(exc).__name__}: {visible(str(exc))[:200]}"
    return f"whykilled: cannot read the record in {visible(str(path))}: {detail}"


def _locked(runs: list[Path], base: Path) -> str:
    what = str(runs[-1]) if len(runs) == 1 else f"{len(runs)} runs under {base}"
    return f"no permission to read {visible(what)} (only root and the user who started a run can)"


def _answer(text: str) -> int:
    """Print what was asked for. Nobody may be reading it, and the disk may be full."""
    # A character that stdout cannot take, as of a progress bar in Latin-1, becomes \u2588.
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    text = text.encode(encoding, "backslashreplace").decode(encoding)
    try:
        print(text, end="", flush=True)
    except OSError as exc:
        # What is left in the buffer would fail once more when Python ends.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        if isinstance(exc, BrokenPipeError):  # the reader went away: `whykilled why | head`
            return 0
        print(f"whykilled: cannot write the answer: {exc.strerror}", file=sys.stderr)
        return 1
    return 0


def _read_run(path: Path) -> tuple[Record, Diagnosis]:
    """A record and its diagnosis, settled where a moment of patience can settle it.

    A run in another container of this machine cannot be looked up, and one that was killed
    a moment ago looks like one that goes on. Wait for its next entry, or until there should
    have been one.
    """
    record = load_record(path, every=False)
    diagnosis = classify(record)
    wait = diagnosis.settles_in
    if wait is None or wait > PATIENCE:
        return record, diagnosis
    print(
        "whykilled: waiting a moment to see whether this run still writes to its record",
        file=sys.stderr,
    )
    seen, until = record.supervisor_last(), time.monotonic() + wait + 0.1
    while diagnosis.settles_in is not None and time.monotonic() < until:
        time.sleep(0.25)
        record = load_record(path, every=False)
        diagnosis = classify(record)
        if record.supervisor_last() != seen:
            break
    return record, diagnosis


def _why(args: argparse.Namespace) -> int:
    if args.lines < 0:
        print("whykilled why: --lines cannot be negative", file=sys.stderr)
        return 2
    base = base_dir(args.dir)
    try:
        path = find_run(base, args.run)
    except AmbiguousRun as exc:
        ids = [str(name) for name in exc.args]
        some = f"the last {SHOWN_IDS} are " if len(ids) > SHOWN_IDS else ""
        print(
            f"whykilled: {len(ids)} runs match {args.run!r}, so give more of the id: "
            f"{some}{', '.join(ids[-SHOWN_IDS:])}",
            file=sys.stderr,
        )
        return 1
    locked = locked_runs(base)
    if path is None:
        named = Path(args.run).expanduser() if args.run else None
        if named is not None and named.is_dir():
            locked = [] if may_read(named) else [named]
        elif args.run:
            locked = [run for run in locked if run.name.startswith((args.run, RUNS))]
        if locked:
            print(f"whykilled: {_locked(locked, base)}", file=sys.stderr)
        elif named is not None and named.is_dir():
            print(
                f"whykilled: {visible(args.run)} is not a record that whykilled wrote "
                "(it has no meta.json from whykilled)",
                file=sys.stderr,
            )
        elif args.run:
            print(f"whykilled: no run matches {args.run!r} under {base}", file=sys.stderr)
        else:
            print(
                f"whykilled: no recorded run under {base}. "
                "Start one with `whykilled run -- <command>`.",
                file=sys.stderr,
            )
        return 1
    try:
        record, diagnosis = _read_run(path)
        if args.json:
            text = json.dumps(to_json(record, diagnosis, lines=args.lines), indent=2) + "\n"
        else:
            text = render(record, diagnosis, all_stacks=args.all, lines=args.lines)
    except Exception as exc:  # a record damaged in a way that the checks on load did not catch
        print(_unreadable(path, exc), file=sys.stderr)
        return 1
    newer = [run for run in locked if run.name > path.name]
    if newer and not args.run:
        print(f"whykilled: not the latest run: {_locked(newer, base)}", file=sys.stderr)
    return _answer(text)


def _list(args: argparse.Namespace) -> int:
    base = base_dir(args.dir)
    runs = list_runs(base)
    locked = locked_runs(base)
    if locked:
        print(f"whykilled: {_locked(locked, base)}", file=sys.stderr)
    elif not runs:
        print(f"whykilled: no recorded run under {base}", file=sys.stderr)
    if not runs:
        return 1
    rows = [("RUN", "STARTED", "LENGTH", "ENDED AS", "COMMAND")]
    for path in runs:
        try:
            record = load_record(path, every=False)
            diagnosis = classify(record)
            rows.append(
                (
                    path.name,
                    fmt_day(record.started),
                    fmt_secs(diagnosis.facts.get("duration")),
                    # Elsewhere, and cannot be looked up: `why` says more.
                    diagnosis.cause + ("?" if "place" in diagnosis.facts else ""),
                    fmt_command(record.meta.get("argv") or [], 60),
                )
            )
        except Exception:
            rows.append((path.name, "?", "?", "unreadable", ""))
    widths = [max(len(row[i]) for row in rows) for i in range(4)]
    lines = []
    for row in rows:
        cells = [cell.ljust(width) for cell, width in zip(row[:4], widths, strict=True)]
        lines.append("  ".join([*cells, row[4]]) + "\n")
    return _answer("".join(lines))


def _look(args: argparse.Namespace) -> int:
    try:
        return _why(args) if args.action == "why" else _list(args)
    except OSError as exc:  # a relative --dir in a directory that was deleted, for one
        print(f"whykilled: cannot look for records: {exc.strerror}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if os.name != "posix":
        print("whykilled runs on Linux and macOS only.", file=sys.stderr)
        return 2
    try:
        if args.action == "run":
            own = sys.argv[1 : len(sys.argv) - len(args.cmd)]
            return _run(args, ["whykilled", *own] if argv is None else [])
        if args.action in ("why", "list"):
            return _look(args)
    except KeyboardInterrupt:  # Ctrl-C while no job was running
        return _end_by_interrupt()
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
