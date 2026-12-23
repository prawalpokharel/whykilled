"""Let a job run out of memory in a systemd scope, many times, and check every report.

    sudo python scripts/systemd_scope.py [COUNT]

The kernel kills the job when the scope is at its limit of 100 MiB. systemd then sends SIGTERM
to the rest of the scope, and that is whykilled. The memory of the job may not be free by then,
so the kernel may kill whykilled as well when that needs some. The script counts how often.
Either way the exit code has to be 137, and `whykilled why` has to name the kill for memory.

Needs a Linux with systemd, and root: for the scopes, and to read the kernel log.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

LEAK = Path(__file__).resolve().parent.parent / "examples" / "leak.py"
WHYKILLED = [sys.executable, "-m", "whykilled"]
SCOPE = [
    *("systemd-run", "--scope", "--quiet"),
    *("--property=MemoryMax=100M", "--property=MemorySwapMax=0"),
]


def output(*argv: str) -> str:
    return subprocess.run(argv, stdout=subprocess.PIPE, text=True, check=True).stdout


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    systemd = output("systemctl", "--version").splitlines()[0]
    policy = output("systemctl", "show", "--property=DefaultOOMPolicy").strip()
    print(f"Linux {platform.release()}, {systemd}, Python {platform.python_version()}")
    print(f"{count} runs of examples/leak.py in a scope with MemoryMax=100M, and {policy}")
    right = second = 0
    with tempfile.TemporaryDirectory() as records:
        for _ in range(count):
            done = subprocess.run(
                [*SCOPE, *WHYKILLED, "run", "--dir", records, "--", sys.executable, str(LEAK)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            report = json.loads(output(*WHYKILLED, "why", "--dir", records, "--json"))
            found = done.returncode, report["cause"], report["confidence"]
            logged = any("the kernel log names pid" in line for line in report["evidence"])
            if found == (137, "oom-cgroup", "high") and logged:
                right += 1
            else:
                print("\nWRONG:", *found, done.stdout, json.dumps(report, indent=1), sep="\n")
            second += not report["facts"]["exit_recorded"]
    print(f"exit code 137, and a cgroup out-of-memory kill with high confidence: {right}")
    print(f"whykilled was killed as well: {second}")
    return 0 if right == count else 1


if __name__ == "__main__":
    sys.exit(main())
