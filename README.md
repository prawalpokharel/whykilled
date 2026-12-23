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

[examples/leak.py] keeps every record it loads. Here it runs in a container of the
repository's Dockerfile, limited to 256 MiB:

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

whykilled: `python leak.py` was killed by SIGKILL after 1.63 s (exit status 137)

Likely cause: cgroup out-of-memory kill  [confidence: high]
  The kernel's OOM killer killed the command because the cgroup reached its memory limit of 256.0
  MiB.

Evidence
  - memory.events oom_kill rose from 0 to 1; the rise showed in the reading taken right after the
    end
  - memory.events oom rose from 0 to 1: the cgroup reached its limit and reclaim could not free
    enough
  - memory.events max rose from 0 to 25: allocations ran into the limit that many times
  - memory.max is 256.0 MiB; memory.current was 254.9 MiB (100%) at the last sample, 0.02 s before
    the end; the highest value seen during this run is 256.0 MiB
  - in that sample the cgroup held 252.9 MiB anonymous memory (heap and stacks), 1.6 MiB kernel
    memory
  - swap is not available to this cgroup (memory.swap.max is 0)
  - /proc/vmstat oom_kill rose from 1 to 2 on this machine; the rise showed in the reading taken
    right after the end
  - process tree RSS was 246.4 MiB at the last sample, 0.02 s before the end; it grew from 1.6 MiB
    in the 1.60 s before that (152.7 MiB/s)
  - no signal reached whykilled before the kill

Last Python stack (most recent call last)
  pid 9, thread MainThread, sampled 0.02 s before the end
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
  - To confirm from outside: `docker inspect -f '{{.State.OOMKilled}}' <container>`, `kubectl
    describe pod <pod>` (Reason: OOMKilled), or on the host `dmesg -T | grep -i 'killed process'`.

Record: /root/.local/state/whykilled/whykilled-runs/20261223-082331-714-1
`whykilled why` prints this report again; add `--lines N` for more output.
```

The exit code of that command is 137, the same as without whykilled. The stack is the last
sample that was taken before the kill, and the report says how old it is.

## Install

```bash
pip install whykilled
```

It needs Python 3.10 or newer and nothing outside the standard library. The job may use
another Python than whykilled does, or none.

## Usage

```bash
whykilled run -- python train.py --epochs 10
```

The command runs as usual. Its output passes through, and so does its exit code, which is
128 plus the signal number when a signal ended the command. whykilled writes to stderr:

- the report, when the job was killed or crashed
- one line after an ordinary error exit, or when the command left by itself after it was
  asked to stop
- nothing after a clean exit

```bash
whykilled why
```

This prints the report for the most recent run again, with more of the output. It also works
while a job runs. `whykilled why --all` adds every thread and every Python process,
`whykilled why --json` prints the report as JSON, and `whykilled list` lists the recorded
runs. `whykilled run --help` and `whykilled why --help` show the other options.

Records are kept in a `whykilled-runs` folder under `~/.local/state/whykilled`, and the
last 20 runs are kept. `--dir` or `WHYKILLED_DIR` moves them. Only root and the user who
started a run can read its record, because it holds the command line and the last output.

### In a container

Install whykilled in the image and start the job with it. `docker stop` and `docker kill`
end whykilled together with the job when it is the first process of the container, so
nothing is left to print a report. Put the records on a volume and ask afterwards:

```console
$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records whykilled-dev \
      whykilled run -- python ignores_sigterm.py
$ docker stop -t 3 job
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled why
whykilled: waiting a moment to see whether this run still writes to its record
whykilled: `python ignores_sigterm.py`: the record stops after 3.92 s with no exit entry

Likely cause: stop request, then SIGKILL after the grace period  [confidence: medium]
  Something asked the job to stop with SIGTERM and, about 2.92 s later, killed whykilled, and the
  command with it. This is how an orchestrator stop, a preemption or a time limit ends a job that
  does not exit in time.

Evidence
  - the record stops at 08:23:38.923 with no exit entry: whykilled was stopped, so the end itself
    was not observed
  - whykilled has the kernel kill the command when whykilled dies (PR_SET_PDEATHSIG), so the command
    ended with it, even if only whykilled was killed. A command that runs as another user, as with
    `sudo`, is the exception: it may have run on
  - whykilled received SIGTERM at 08:23:35.999 and forwarded it to the command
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
whykilled: `python busy.py`: the record stops after 0.97 s with no exit entry

Likely cause: everything was stopped at once, with no warning and no memory pressure  [confidence: medium]
  Every process of the job, whykilled included, stopped at once. There was no stop request before it
  and no sign of memory running out in the last samples. A SIGKILL to the whole container or process
  group does this, and so does the machine going away. So does a SIGKILL to whykilled alone, because
  the command dies with it.
$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records whykilled-dev whykilled list
RUN                    STARTED              LENGTH  ENDED AS        COMMAND
20261223-082335-002-1  2026-12-23 08:23:35  3.92 s  term-then-kill  python ignores_sigterm.py
20261223-082344-030-1  2026-12-23 08:23:44  0.97 s  vanished        python busy.py
```

For a few seconds after such an end, the run cannot be told from one that goes on in the
other container, so `whykilled why` waits to see whether the record still grows.

## What the report can say

| Reported cause | What it rests on |
| --- | --- |
| cgroup out-of-memory kill | an `oom_kill` counter rose as the job died, and the job's cgroup or a parent of it reached its memory limit |
| host out-of-memory kill | an `oom_kill` counter rose as the job died, no cgroup limit was reached, and the machine was nearly out of memory |
| out-of-memory kill (the limit that was hit is not visible from here) | an `oom_kill` counter rose as the job died, and neither a limit that was reached nor a shortage of the machine shows |
| stop request, then SIGKILL after the grace period | whykilled received a stop signal, the command got it, and SIGKILL followed within 15 minutes |
| stopped on request | whykilled received a stop signal, and the command left by itself within 2 minutes, unless its output or exit code points to an error of its own ([docs/details.md] has the rules) |
| CPU time limit of the process | SIGKILL when the command had used up its hard CPU time limit, as set by `ulimit -t` (Linux) |
| SIGKILL sent by a process, with no memory pressure | SIGKILL with no stop request and no OOM kill of the command, while memory was not short |
| SIGKILL sent by a process while memory was running out | the same, with memory short, and the job held at least half of the memory in use or its cgroup was at its own limit: a userspace watchdog such as systemd-oomd is the likely sender |
| everything was stopped at once, with no warning and no memory pressure | the record ends with no exit entry and no stop request |
| whykilled was stopped with no warning | the same, where nothing shows whether the command stopped with whykilled |
| whykilled was stopped, but the job ran on | the record ends with no exit entry, and the command is still running, or a Python process of the job wrote stack samples or exited after whykilled stopped |
| unknown | nothing in the record separates these cases |

A crash in native code, an unhandled SIGTERM and an ordinary error exit are reported as what
they are. Each report gives a confidence (high, medium or low), the evidence, a list of what
could not be observed, and what to check next. [docs/details.md] has the rules.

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
- At a terminal, pagers and other programs that read single keys need `--no-capture`.
  `less`, `more` and `git log` do not react to `q` without it.
- A program that is not Python gets everything except a stack. So does a Python that was
  started with `-I`, `-E` or `-S`, a Python without the GIL and, before Python 3.15, one
  that runs more than one interpreter.
- A piped Python stdout becomes line-buffered, so that the last lines are not lost in a
  buffer when the job is killed. `--keep-buffering` turns that off.
- whykilled runs in the job's cgroup, and its memory counts against the limit: 16.9 MiB for
  itself and 2.3 MiB for an idle copy of itself in the recorded Linux run.

[docs/details.md] has the rest: how signals, terminals and output are handled, what is
recorded, and more limits.

## Overhead

On GitHub's Linux runner, 10 stacks per second cost a CPU-bound job 0.09% of one core, and
at most 0.88% on its macOS runner. The CPU time of whole runs changed by +0.15% on Linux and
+0.48% on macOS, which is within the noise. Starting a job took 54 ms longer on Linux and
112 ms on macOS, and a printed line cost about 4 µs more CPU time.

One kind of job pays more: a loop with a short system call every 58 to 111 µs. The sampler
kept waiting for the interpreter lock there and was woken at most of these calls. On Linux
the loop got 2 to 7% less done in all four recorded runs. On macOS it got 3% and 7% less
done in two of four runs, and the other two were within the noise. [docs/details.md] has the
tables and how this was measured.

## macOS

macOS has no cgroups and no OOM-kill counter. whykilled records the memory footprint of
the process tree and the system's memory pressure level, and it lowers its confidence: a
kill for memory cannot be ruled out there. The start of a report for a job that another
process killed with `kill -9`:

```console
whykilled: `python examples/killed_from_outside.py` was killed by SIGKILL after 2.10 s (exit status 137)

Likely cause: SIGKILL sent by a process, with no memory pressure  [confidence: medium]
  A process sent SIGKILL to the command: any with the right to do that, the job itself included. The
  record shows no out-of-memory kill, no sign of memory running out and no stop request before it.

Evidence
  - macOS memory pressure level was normal at the last sample, 0.54 s before the end (83% of memory
    free by the kernel's count)
  - process tree memory footprint was 10.0 MiB at the last sample, 0.54 s before the end
  - no signal reached whykilled before the kill
```

## What was checked

- [GitHub Actions][tests] runs the test suite for every push to `main`: on Linux x86-64 and
  on macOS 26 (Apple silicon) with Python 3.10 to 3.15, and on Linux arm64 with Python 3.12.
  With the code of this version, 573 to 584 tests passed on each and 5 to 17
  were skipped. Most tests start real processes and send real signals. The classification
  tests use synthetic records and fake cgroup trees. Ctrl-C and Ctrl-Z are tested on a
  pseudo-terminal, with a small job-control shell written for the tests in place of bash or
  zsh. Ctrl-C in a loop of a script is tested with sh, bash and zsh, where they are installed.
- The same workflow runs the suite as root in a container, and the container tests
  (`pytest -m docker`): a cgroup OOM kill at 256 MiB, shared memory that runs out, a job that
  fills the disk of its record, a `kill -9` from outside, `docker stop`, `docker kill`, the
  exit code after Ctrl-C when whykilled is the first process, and a job on Python 3.7, which
  is too old for whykilled itself.
- It also runs `sh scripts/docker_cases.sh`, which gave the container examples above. Its
  output is [recorded/docker_cases.log]. The script gives its container and volume unique
  names and prints them as `job` and `records`. The macOS example is from
  [recorded/macos_example.log].

Not checked: cgroup v1, a host OOM kill, userspace OOM killers such as systemd-oomd and
earlyoom, Kubernetes, Slurm, GPUs and `nvidia-smi` (a fake one stands in for it in a test), a
readable kernel log, network file systems, and bash and zsh job control.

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
[docs/details.md]: https://github.com/prawalpokharel/whykilled/blob/main/docs/details.md
[recorded/docker_cases.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/docker_cases.log
[recorded/macos_example.log]: https://github.com/prawalpokharel/whykilled/blob/main/recorded/macos_example.log
[LICENSE]: https://github.com/prawalpokharel/whykilled/blob/main/LICENSE
[tests]: https://github.com/prawalpokharel/whykilled/actions/workflows/tests.yml
