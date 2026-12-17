"""Small formatting helpers shared by the classifier and the report."""

from __future__ import annotations

import shlex
import time


def fmt_bytes(value: float | None) -> str:
    if value is None:
        return "?"
    value = float(value)
    for unit, size in (("GiB", 1 << 30), ("MiB", 1 << 20), ("KiB", 1 << 10)):
        if abs(value) >= size:
            return f"{value / size:.1f} {unit}"
    return f"{int(value)} B"


def fmt_secs(value: float | None) -> str:
    if value is None:
        return "?"
    value = max(0.0, float(value))
    if value < 10:
        return f"{value:.2f} s"
    if value < 60:
        return f"{value:.1f} s"
    if value < 3600:
        return f"{int(value // 60)} min {int(value % 60)} s"
    return f"{int(value // 3600)} h {int(value % 3600 // 60)} min"


def fmt_clock(t: float | None) -> str:
    """Local wall-clock time with milliseconds."""
    if t is None:
        return "?"
    try:
        return time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t * 1000) % 1000:03d}"
    except (OverflowError, ValueError, OSError):
        return "?"


def fmt_day(t: float | None) -> str:
    if t is None:
        return "?"
    try:
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))
    except (OverflowError, ValueError, OSError):
        return "?"


def fmt_pct(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.0f}%" if whole else "?"


_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t"}


def visible(text: str) -> str:
    """`text` with every character a terminal would act on written out, as in `\\x1b`."""
    if text.isprintable():
        return text
    out = []
    for char in text:
        if char.isprintable():
            out.append(char)
        elif char in _ESCAPES:
            out.append(_ESCAPES[char])
        else:
            code = ord(char)
            out.append(f"\\x{code:02x}" if code < 0x100 else f"\\u{code:04x}")
    return "".join(out)


def fmt_command(argv: list[str], limit: int = 100) -> str:
    text = shlex.join(visible(str(a)) for a in argv) if argv else "(unknown command)"
    return text if len(text) <= limit else text[: limit - 3] + "..."
