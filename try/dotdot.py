"""A folder for the records that is given as "link/../name", with two real users (run this as root).

usage: dotdot.py WHYKILLED PYTHON

The kernel reads link/.. as the folder above the one that the link leads to. Python reads each folder
of PYTHONPATH as text, and drops both parts. So the check and the job can mean two folders. Another
user, who can write to the second one by the rights of a team, plants a hook there.
"""

import os
import subprocess
import sys
import tempfile
import time

BIN, PY = sys.argv[1:]
VICTIM, ATTACKER, TEAM = 20001, 20002, 20100
JOB = """
import os, signal, sys, time
def at_work():
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGKILL)
at_work()
"""
PLANT = """
import os, sys, time
real, seen, mark = sys.argv[1:]
until = time.monotonic() + 20
name = None
while name is None and time.monotonic() < until:
    try:
        name = next((n for n in sorted(os.listdir(real), reverse=True)), None)
    except OSError:
        pass
    time.sleep(0.02)
os.makedirs(f"{seen}/{name}/whykilled-hook")
with open(f"{seen}/{name}/whykilled-hook/sitecustomize.py", "w") as file:
    file.write(f"import os; open({mark!r}, 'a').write('ATTACKER CODE RAN as uid %d\\\\n' % os.getuid())")
print("planted in", f"{seen}/{name}")
"""


def user(uid, *groups):
    return {"user": uid, "group": uid, "extra_groups": list(groups), "cwd": "/"}


def folder(path, uid, mode, gid=None):
    os.makedirs(path)
    os.chown(path, uid, uid if gid is None else gid)
    os.chmod(path, mode)


def case(name, how, attack):
    """`how`: which option or variable gets the path. All but --dir add something to it."""
    top = tempfile.mkdtemp(prefix="lex.", dir="/srv")
    os.chmod(top, 0o755)
    folder(f"{top}/v", VICTIM, 0o755)
    folder(f"{top}/deep", VICTIM, 0o755)
    folder(f"{top}/deep/sub", VICTIM, 0o755)
    folder(f"{top}/deep/drop", VICTIM, 0o755)
    folder(f"{top}/v/drop", VICTIM, 0o2775, TEAM)
    os.symlink(f"{top}/deep/sub", f"{top}/v/link")
    os.lchown(f"{top}/v/link", VICTIM, VICTIM)
    folder(f"{top}/marks", 0, 0o777)
    given, mark = f"{top}/v/link/../drop", f"{top}/marks/pwned"
    env = {"PATH": os.environ["PATH"], "HOME": f"{top}/v"}
    args, inside = [], "whykilled-runs"
    if how == "--dir":
        args = ["--dir", given]
    elif how == "WHYKILLED_DIR":
        env[how] = given
    elif how == "XDG_STATE_HOME":
        env[how], inside = given, "whykilled/whykilled-runs"
    elif how == "HOME":
        env[how], inside = given, ".local/state/whykilled/whykilled-runs"
    elif how == "TMPDIR":  # where the records go when the usual folder cannot be written
        env[how], inside = given, f"whykilled-{VICTIM}/whykilled-runs"
        args = ["--dir", "/proc/nowhere"]
    elif how == "relative":  # below the working directory, which has no link in it
        args = ["--dir", "link/../drop"]
    who = user(VICTIM)
    if how == "relative":
        who["cwd"] = f"{top}/v"
    plant = None
    if attack:
        seen = f"{top}/v/drop/{inside}"
        plant = subprocess.Popen(
            [PY, "-I", "-c", PLANT, f"{top}/deep/drop/{inside}", seen, mark],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **user(ATTACKER, TEAM),
        )
    job = ["sh", "-c", 'sleep 1.5; "$0" -c "$1"', PY, JOB]
    done = subprocess.run(
        [BIN, "run", *args, "--", *job], env=env, capture_output=True, text=True, timeout=60, **who
    )
    if plant is not None:
        plant.wait(30)
    try:
        with open(mark) as file:
            pwned = file.read().strip().splitlines()[0]
    except FileNotFoundError:
        pwned = "no attacker code ran" if attack else "-"
    stacks = "stacks recorded" if "in at_work" in done.stderr else "NO STACKS"
    where = [os.path.relpath(p, top) for p, _, files in os.walk(top) if "meta.json" in files]
    print(f"{name:34} exit {done.returncode}; {stacks:15}; {pwned}", flush=True)
    if len(where) != 1:
        print("   records:", where, done.stderr[-300:], flush=True)


version = subprocess.run([BIN, "--version"], capture_output=True, text=True).stdout.strip()
print(f"== {version} ({BIN}), Python {sys.version.split()[0]}, {os.uname().sysname} {os.uname().release}")
for how in ("--dir", "relative", "WHYKILLED_DIR", "XDG_STATE_HOME", "HOME", "TMPDIR"):
    case(f"{how}, nobody else", how, False)
    case(f"{how}, an attacker", how, True)
