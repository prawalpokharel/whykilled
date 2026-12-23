"""Let jobs run out of memory in a systemd scope, many times, and check every report.

    sudo python scripts/systemd_scope.py [COUNT]

The scope has a limit of 100 MiB, and each of these jobs runs COUNT times:

- The command takes the memory, and the kernel kills it. systemd then sends SIGTERM to the
  rest of the scope, and that is whykilled.
- A child of the command takes the memory. The SIGTERM of systemd ends the command then.
- whykilled is outside of the scope, and its command is the `systemd-run` that makes it.

Before version 253 systemd stopped services only, and left the rest of a scope alone.

The memory of the killed process may not be free when whykilled needs some, and then the kernel
may kill whykilled as well. The script counts how often. Either way `whykilled why` has to name
the kill for memory, and the process that the kernel log has.

Needs a Linux with systemd, and root: for the scopes, and to read the kernel log.
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

LEAK = [sys.executable, str(Path(__file__).resolve().parent.parent / "examples" / "leak.py")]
PARENT = ["sh", "-c", '"$@"; code=$?; sleep 2; exit $code', "sh"]
WHYKILLED = [sys.executable, "-m", "whykilled"]
SCOPE = [
    *("systemd-run", "--scope", "--quiet"),
    *("--property=MemoryMax=100M", "--property=MemorySwapMax=0"),
]


def output(*argv: str) -> str:
    return subprocess.run(argv, stdout=subprocess.PIPE, text=True, check=True).stdout


def right(code: int, report: dict, expected: tuple[int, str]) -> bool:
    if not report["facts"]["exit_recorded"]:
        expected = (137, "high")  # whykilled was killed with the job
    logged = any("the kernel log names pid" in line for line in report["evidence"])
    return logged and (code, report["cause"], report["confidence"]) == (
        expected[0],
        "oom-cgroup",
        expected[1],
    )


def main() -> int:
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    systemd = output("systemctl", "--version").splitlines()[0]
    policy = output("systemctl", "show", "--property=DefaultOOMPolicy").strip()
    stops = int(systemd.split()[1]) >= 253
    sys.stdout.reconfigure(line_buffering=True)
    print(f"Linux {platform.release()}, {systemd}, Python {platform.python_version()}")
    print(f"{count} runs of each job in a scope with MemoryMax=100M, and {policy}", end="")
    print("" if stops else ", which is for services only before systemd 253")
    failed = 0
    with tempfile.TemporaryDirectory() as records:
        run = [*WHYKILLED, "run", "--dir", records, "--"]
        jobs = {
            "The command takes the memory": ([*SCOPE, *run, *LEAK], (137, "high")),
            "A child of the command does": (
                [*SCOPE, *run, *PARENT, *LEAK],
                (143, "medium") if stops else (137, "high"),
            ),
            "The scope is the command's own": ([*run, *SCOPE, *LEAK], (137, "high")),
        }
        for name, (argv, expected) in jobs.items():
            good = second = 0
            for _ in range(count):
                done = subprocess.run(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=120,
                )
                code = done.returncode if done.returncode >= 0 else 128 - done.returncode
                report = json.loads(output(*WHYKILLED, "why", "--dir", records, "--json"))
                second += not report["facts"]["exit_recorded"]
                if right(code, report, expected):
                    good += 1
                else:
                    print("\nWRONG:", code, done.stdout, json.dumps(report, indent=1), sep="\n")
            print(f"{name}: {good} of {count} reports were right.", end=" ")
            print(f"Runs that killed whykilled as well: {second}")
            failed += count - good
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
