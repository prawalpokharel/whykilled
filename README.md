# whykilled

A job ends with `Killed`, or with exit code 137, and nothing says why. whykilled runs the
job under a small supervisor that keeps a rolling record on disk while the job runs. When
the job dies, it reads the record and prints the likely cause, the evidence for it, the
last Python stack and the last lines of output.

```bash
whykilled run -- python train.py
```

Linux is the main target. On macOS there is less to see, and the report says what is
missing.

## Example

[examples/leak.py] keeps every record it loads. Here it runs in a container that is limited
to 256 MiB. In a checkout of the repository,
`docker build -t whykilled-dev --target runtime .` builds the image:

```console
$ docker run --rm --memory=256m --memory-swap=256m whykilled-dev whykilled run -- python leak.py
holding 16 MiB
holding 32 MiB
holding 48 MiB
holding 64 MiB
holding 80 MiB
holding 96 MiB
holding 112 MiB
holding 128 MiB
holding 144 MiB
holding 160 MiB
holding 176 MiB
holding 192 MiB
holding 208 MiB
holding 224 MiB

whykilled: `python leak.py` was killed by SIGKILL after 1.62 s (exit status 137)

Likely cause: cgroup out-of-memory kill  [confidence: high]
  The kernel's OOM killer killed the command because the cgroup reached its memory limit of 256.0
  MiB.

Evidence
  - memory.events oom_kill rose from 0 to 1; the rise showed 0.02 s before the end, and the command
    had been sent SIGKILL by then
  - memory.events oom rose from 0 to 1: the cgroup reached its limit and reclaim could not free
    enough
  - memory.events max rose from 0 to 37: allocations ran into the limit that many times
  - memory.max is 256.0 MiB; memory.current was 242.9 MiB (95%) 0.12 s before the end, in the last
    sample before the kill; the highest value seen during this run is 256.0 MiB
  - in that sample the cgroup held 240.6 MiB anonymous memory (heap and stacks), 1.6 MiB kernel
    memory
  - swap is not available to this cgroup (memory.swap.max is 0)
  - /proc/vmstat oom_kill rose from 6 to 7 on this machine; the rise showed 0.02 s before the end
  - process tree RSS was 232.8 MiB at the last sample, 0.12 s before the end; it grew from 2.9 MiB
    in the 1.50 s before that (153.0 MiB/s)
  - whykilled recorded no signal before the kill

Last Python stack (most recent call last)
  pid 9, thread MainThread, sampled 0.11 s before the end
    File "/examples/leak.py", line 34, in <module>
      train(
    File "/examples/leak.py", line 26, in train
      load_batch(cache, step_mib, seconds)
    File "/examples/leak.py", line 18, in load_batch
      time.sleep(seconds / mib)  # stands in for reading one record from disk

Last stdout (last line 0.11 s before the end)
  | holding 160 MiB
  | holding 176 MiB
  | holding 192 MiB
  | holding 208 MiB
  | holding 224 MiB

Not observable
  - the kernel log: /dev/kmsg could not be read (No such file or directory)
  - signals sent straight to the command that it caught or ignored: only signals that passed through
    whykilled, or that ended the command, are recorded
  - GPU memory: nvidia-smi was not found

Check next
  - Raise the memory limit or lower the job's peak memory use.
  - To confirm from outside: `kubectl describe pod <pod>` (Reason: OOMKilled), `docker inspect -f
    '{{.State.OOMKilled}}' <container>` (Docker misses some of these kills and says `false`), or on
    the host `dmesg -T | grep -i 'killed process'`.

Record: /root/.local/state/whykilled/whykilled-runs/20261226-082528-954-1
`whykilled why` prints this report again; add `--lines N` for more output.
```

The exit code of that command is 137, the same as without whykilled. The stack is the last
sample that was taken before the kill, and the report says how old it is.

## Install

```bash
pip install whykilled
```

It needs Python 3.10 or newer on Linux or macOS, and nothing outside the standard library. It
does not run on Windows. The job may use another Python than whykilled does, or none. So
`pipx install whykilled` works too, for example where newer versions of Debian and Ubuntu
refuse `pip install` outside of a virtual environment.

## Usage

```bash
whykilled run -- python train.py --epochs 10
```

The command runs as usual. Its output passes through, and so does its exit code, which is
128 plus the signal number when a signal ended the command. whykilled writes to stderr:

- the report, when the job was killed, crashed, or was ended by Ctrl-C
- one line after an ordinary error exit, or when the command left by itself after it was
  asked to stop
- nothing after a clean exit

```bash
whykilled why
```

This prints the report for the most recent run again, with more of the output. It also works
while a job runs. `whykilled why --all` adds every thread and every Python process, and
`whykilled why --json` prints the report as JSON. `whykilled list` lists the recorded runs,
and `whykilled why` takes the id of one, or the beginning of it. `whykilled run --help` and
`whykilled why --help` show the other options.

Records are kept in a `whykilled-runs` folder under `~/.local/state/whykilled`, and the
last 20 runs are kept. `--dir` or `WHYKILLED_DIR` moves them. Only root and the user who
started a run can read its record, because it holds the command line and the last output.

### In a container

Install whykilled in the image and start the job with it:

```dockerfile
RUN pip install whykilled
CMD ["whykilled", "run", "--", "python", "train.py"]
```

`docker stop` sends its request to the first process of the container only. When that is a
shell script, start the job there with `exec whykilled run -- ...`. Otherwise the request
does not reach whykilled, and the report cannot tell of it.

Put the records on a volume, because some kills end whykilled together with the job, and then
nothing is left to print a report:

- `docker kill`, and `docker stop` when the job has not ended within the grace period.
- An out-of-memory kill when `memory.oom.group` is set for the container. The kernel then
  kills every process in it. On cgroup v2 the kubelet sets it for each container, unless
  [singleProcessOOMKill] is on. [examples/pod.yaml] is a Kubernetes pod whose log then says at
  the next attempt why the one before was killed, and [docs/details.md] shows that log.

Ask afterwards, from another container:

```console
$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records whykilled-dev \
      whykilled run -- python ignores_sigterm.py
$ docker stop -t 3 job
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled why
whykilled: waiting a moment to see whether this run still writes to its record
whykilled: `python ignores_sigterm.py`: the record stops after 3.92 s with no exit entry

Likely cause: stop request, then SIGKILL after the grace period  [confidence: medium]
  Something asked the job to stop with SIGTERM and, about 2.94 s later, killed whykilled, and the
  command with it. This is how an orchestrator stop, a preemption or a time limit ends a job that
  does not exit in time.

Evidence
  - the record stops at 08:25:36.260 with no exit entry: whykilled was stopped, so the end itself
    was not observed
  - whykilled has the kernel kill the command when whykilled dies (PR_SET_PDEATHSIG), so the command
    ended with it, even if only whykilled was killed. A command that runs as another user, as with
    `sudo`, is the exception: it may have run on
  - whykilled received SIGTERM at 08:25:33.318 and forwarded it to the command
```

That is the start of the report. A job ended with `docker kill` leaves no stop request in
the record, and the report says so:

```console
$ docker rm job
$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records whykilled-dev \
      whykilled run -- python busy.py
$ docker kill job
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled why
whykilled: waiting a moment to see whether this run still writes to its record
whykilled: `python busy.py`: the record stops after 0.89 s with no exit entry

Likely cause: everything was stopped at once, with no warning and no memory pressure  [confidence: medium]
  Every process of the job, whykilled included, stopped at once. There was no stop request before it
  and no sign of memory running out in the last samples, and the kernel's OOM killer did not do it:
  its counter for this machine has not moved since. A SIGKILL to the whole container or process
  group does this, and so does the machine going away. So does a SIGKILL to whykilled alone, because
  the command dies with it.
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled list
RUN                    STARTED              LENGTH  ENDED AS        COMMAND
20261226-082532-332-1  2026-12-26 08:25:32  3.92 s  term-then-kill  python ignores_sigterm.py
20261226-082541-179-1  2026-12-26 08:25:41  0.89 s  vanished        python busy.py
```

For a few seconds after such an end, the run cannot be told from one that goes on in the
other container, so `whykilled why` waits to see whether the record still grows.

## What the report can say

| Reported cause | What it rests on |
| --- | --- |
| cgroup out-of-memory kill | an `oom_kill` counter rose as the job died, and the job's cgroup or a parent of it reached its memory limit |
| host out-of-memory kill | an `oom_kill` counter rose as the job died, no cgroup limit was reached, and the machine was nearly out of memory, or every cgroup that could have a limit is visible. Where no counter can be read, as on macOS: SIGKILL while memory was running out, with low confidence |
| out-of-memory kill (the limit that was hit is not visible from here) | an `oom_kill` counter rose as the job died, and neither a limit that was reached nor a shortage of the machine shows |
| stop request, then SIGKILL after the grace period | whykilled received a stop signal, the command got it, and SIGKILL followed within 15 minutes |
| stopped on request | whykilled received a stop signal, and the command left by itself within 2 minutes, unless its output or exit code points to an error of its own ([docs/details.md] has the rules) |
| CPU time limit of the process | SIGKILL when the command had used up its hard CPU time limit, as set by `ulimit -t` (Linux) |
| SIGKILL sent by a process, with no memory pressure | SIGKILL with no stop request and no OOM kill of the command, while memory was not short |
| SIGKILL sent by a process while memory was running out | the same, with memory short, and the job a likely choice for a userspace watchdog such as systemd-oomd ([docs/details.md] has the rules) |
| everything was stopped at once, with no warning and no memory pressure | the record ends with no exit entry and no stop request |
| whykilled was stopped with no warning | the same, where nothing shows whether the command stopped with whykilled |
| whykilled was stopped, but the job ran on | the record ends with no exit entry, and the command is still running, or a Python process of the job wrote stack samples or exited after whykilled stopped |
| unknown | nothing in the record separates these cases |

A crash in native code, an unhandled SIGTERM and an ordinary error exit are reported as what
they are. A record that just stops is called an out-of-memory kill when memory was about to run
out, or when the kernel's counter or its log points to one. The report on a kill or a crash
gives a confidence (high, medium or low), the evidence, a list of what could not be observed,
and what to check next. [docs/details.md] has the rules.

## Limits

- The stack is a sample, not the moment of death. A native call that holds the interpreter
  lock cannot be sampled until it returns. Busy Python threads, and a loop of many small
  system calls, can keep the lock from the sampler too. The report says how old the last
  stack is.
- The kernel tells neither a process nor its parent who sent a SIGKILL. The report names the
  likely kind of sender from what happened before it.
- whykilled has to run around the job itself. `whykilled run -- docker run ...` observes
  only the Docker client, and the report says that the job ran where it could not be
  observed.
- At a terminal, pagers, an interactive bash and programs that use curses need
  `--no-capture`. Without it `less`, `more` and `git log` do not react to `q`, and in bash
  Ctrl-C (macOS) or Ctrl-Z (Linux) goes wrong.
- A program that is not Python gets everything except a stack. So does a Python that was
  started with `-I`, `-E` or `-S`, a Python without the GIL and, before Python 3.15, one
  that runs more than one interpreter. Since Python 3.12 there are no stacks while a profiler
  such as cProfile runs.
- Where stdout of a Python process leads to whykilled through a pipe, it becomes line-buffered,
  so that the last lines are not lost in a buffer when the job is killed. Files that the job
  opens itself, and pipes between two programs of the job, stay as they are.
  `--keep-buffering` turns it off.
- Other users who can write to the folder of the records can move them away, or put others in
  their place. whykilled loads no code from such a folder. [docs/details.md] says how several
  users can share one.
- whykilled is a Python program too. A `PYTHONPATH` that is meant for another Python can stop
  it before the job starts. `python3 -E -m whykilled run -- ...`, with the Python that
  whykilled is installed in, does without that variable, and the job still gets it.
- whykilled runs in the job's cgroup, and its memory counts against the limit: 19 MiB for
  itself and 2.4 MiB for an idle copy of itself in the recorded Linux runs.

[docs/details.md] has the rest: how signals, terminals and output are handled, what is
recorded, and more limits.

## Overhead

In three runs on GitHub's Linux runners, 10 stacks per second cost a CPU-bound job 0.07 to
0.22% of one core, and 0.04 to 0.38% on its macOS runners. The 95% intervals on macOS reach
from −0.4 to 0.8%. The CPU time of whole runs changed by +0.2 to +0.5% on Linux and by −1.7
to +0.3% on macOS. Starting a job took 64 to 88 ms longer on Linux and 88 to 110 ms on
macOS, and a printed line cost 4 to 6 µs more CPU time.

On Linux one kind of job pays more: a loop with a short system call every 55 to 107 µs. The
sampler kept waiting for the interpreter lock there, and the loop got 3 to 10% less done. On
macOS it got 1% less done in one run, and the other two were within the noise.
[docs/details.md] has the tables and how this was measured.

## macOS

macOS has no cgroups and no OOM-kill counter. whykilled records the memory footprint of
the process tree and the system's memory pressure level, and it lowers its confidence: a
kill for memory cannot be ruled out there. The start of a report for a job that another
process killed with `kill -9`:

```console
whykilled: `python examples/killed_from_outside.py` was killed by SIGKILL after 2.06 s (exit status 137)

Likely cause: SIGKILL sent by a process, with no memory pressure  [confidence: medium]
  A process sent SIGKILL to the command: any with the right to do that, the job itself included. The
  record shows no out-of-memory kill, no sign of memory running out and no stop request before it.

Evidence
  - macOS memory pressure level was normal at the last sample, 0.31 s before the end (82% of memory
    free by the kernel's count)
  - process tree memory footprint was 10.1 MiB at the last sample, 0.31 s before the end
  - whykilled recorded no signal before the kill
```

## What was checked

- [GitHub Actions][tests] runs the test suite for every push to `main`: on Linux x86-64 and
  on macOS 26 (Apple silicon) with Python 3.10 to 3.15, and on Linux arm64 with Python 3.12.
  With the code of this version, 1027 to 1050 tests passed on each and 12 to 37
  were skipped. Most tests start real processes and send real signals. The classification
  tests use synthetic records and fake cgroup trees. Ctrl-C and Ctrl-Z are tested on a
  pseudo-terminal, with a small job-control shell written for the tests in place of bash or
  zsh. In those two they were only tried by hand, on macOS and for bash on Linux too. Ctrl-C in
  a loop of a script is tested with sh, bash and zsh, where they are installed, and an interactive
  bash as the job with `--no-capture`.
- The same workflow runs the suite as root in the Python images for Alpine, with Python 3.10
  and 3.14, and in a Debian container. In these, two other users also keep their records in one
  folder, and one of them puts a folder of their own in the place of a run of the other.
- It runs the container tests (`pytest -m docker`): a cgroup OOM kill at 256 MiB, one that takes
  the whole container, shared memory that runs out, a job that fills the disk of its record, a
  `kill -9` from outside, `docker stop`, `docker kill`, the exit code after Ctrl-C when whykilled
  is the first process, and a job on Python 3.7, which is too old for whykilled itself.
- It makes 60 OOM kills outside of containers, in systemd scopes with a memory limit: 20 of the
  command, 20 of a child of it, and 20 of a command that has a scope of its own. whykilled runs
  as root there, and each report names the process that the kernel log has.
- More OOM kills were made on GitHub Actions machines for the recordings: in a pod of
  Kubernetes 1.37 ([recorded/kubernetes.log]), of a job that filled a whole machine with 16 GB
  ([recorded/host_oom.log]), and 450 in systemd scopes on each of Ubuntu 22.04, 24.04 and 26.04
  ([recorded/systemd_scope.log]). The first two logs also have what Kubernetes and the kernel
  say about the kill.
- `sh scripts/docker_cases.sh` gave the container examples above. Its output is
  [recorded/docker_cases.log]. The script gives its container and volume unique names and
  prints them as `job` and `records`. The macOS example is from
  [recorded/macos_example.log].

Not checked: cgroup v1, userspace OOM killers such as systemd-oomd and earlyoom, evictions by
the kubelet, Slurm, GPUs and `nvidia-smi` (a fake one stands in for it in a test), and network
file systems.

## Development

From a checkout of the repository:

```bash
python3 -m venv ~/.venvs/whykilled
~/.venvs/whykilled/bin/pip install -e ".[dev]"
~/.venvs/whykilled/bin/pytest -m "not docker"
~/.venvs/whykilled/bin/pytest -m docker
~/.venvs/whykilled/bin/ruff check .
sh scripts/docker_cases.sh
```

`pytest -m docker` and `scripts/docker_cases.sh` need a running Docker daemon.

## License

MIT. See [LICENSE].

[examples/leak.py]: https://github.com/prawalpokharel/whykilled/blob/main/examples/leak.py
[examples/pod.yaml]: https://github.com/prawalpokharel/whykilled/blob/main/examples/pod.yaml
[docs/details.md]: https://github.com/prawalpokharel/whykilled/blob/main/docs/details.md
[recorded/docker_cases.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/docker_cases.log
[recorded/macos_example.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/macos_example.log
[recorded/kubernetes.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/kubernetes.log
[recorded/host_oom.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/host_oom.log
[recorded/systemd_scope.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/systemd_scope.log
[LICENSE]: https://github.com/prawalpokharel/whykilled/blob/main/LICENSE
[singleProcessOOMKill]: https://kubernetes.io/docs/reference/config-api/kubelet-config.v1beta1/
[tests]: https://github.com/prawalpokharel/whykilled/actions/workflows/tests.yml
