#!/bin/sh
# Runs five kill cases in Linux containers and prints what whykilled reports for each.
#
#     sh scripts/docker_cases.sh
#
# Needs a running Docker daemon. The image is built from the Dockerfile as whykilled-dev.
# The container and the volume that this script creates are removed when it ends.
set -eu
cd "$(dirname "$0")/.."

IMAGE=whykilled-dev
NAME="whykilled-case-$$"
VOLUME="$NAME-records"

cleanup() {
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    docker volume rm -f "$VOLUME" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

title() {
    printf '\n==== %s\n\n' "$1"
}

# wait_until COMMAND...: retry once a second, for at most five minutes.
wait_until() {
    tries=0
    until "$@" >/dev/null 2>&1; do
        tries=$((tries + 1))
        if [ "$tries" -ge 300 ]; then
            echo "gave up waiting for: $*" >&2
            exit 1
        fi
        sleep 1
    done
}

logs_show() {
    docker logs "$NAME" 2>&1 | grep -q "$1"
}

docker build -q --target runtime -t "$IMAGE" . >/dev/null

title "1. A job that allocates until the 256 MiB limit of its container kills it"
echo "\$ docker run --rm --memory=256m --memory-swap=256m $IMAGE whykilled run -- python leak.py"
code=0
docker run --rm --memory=256m --memory-swap=256m "$IMAGE" whykilled run -- python leak.py || code=$?
echo "exit code: $code"

title "2. kill -9 from outside the job"
echo "\$ docker run -d --name job $IMAGE whykilled run -- python busy.py /tmp/job.pid"
docker run -d --name "$NAME" "$IMAGE" whykilled run -- python busy.py /tmp/job.pid >/dev/null
wait_until docker exec "$NAME" test -s /tmp/job.pid
wait_until logs_show "step 20"
echo "\$ docker exec job sh -c 'kill -9 \$(cat /tmp/job.pid)'"
docker exec "$NAME" sh -c 'kill -9 "$(cat /tmp/job.pid)"'
code=$(docker wait "$NAME")
echo "\$ docker logs job"
docker logs "$NAME"
echo "exit code: $code"

title "3. docker stop: SIGTERM, then SIGKILL three seconds later"
echo "\$ docker rm job"
docker rm "$NAME" >/dev/null
docker volume create "$VOLUME" >/dev/null
echo "\$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records $IMAGE \\"
echo "      whykilled run -- python ignores_sigterm.py"
docker run -d --name "$NAME" -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" \
    whykilled run -- python ignores_sigterm.py >/dev/null
wait_until logs_show "step 10"
echo "\$ docker stop -t 3 job"
docker stop -t 3 "$NAME" >/dev/null
echo "\$ docker logs job"
docker logs "$NAME"
state=$(docker inspect -f 'exit code: {{.State.ExitCode}}, OOMKilled: {{.State.OOMKilled}}' "$NAME")
echo "$state"
echo "\$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records $IMAGE whykilled why"
docker run --rm -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" whykilled why

title "4. docker kill: SIGKILL to every process of the container at once"
echo "\$ docker rm job"
docker rm "$NAME" >/dev/null
echo "\$ docker run -d --name job -v records:/records -e WHYKILLED_DIR=/records $IMAGE \\"
echo "      whykilled run -- python busy.py"
docker run -d --name "$NAME" -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" \
    whykilled run -- python busy.py >/dev/null
wait_until logs_show "step 20"
echo "\$ docker kill job"
docker kill "$NAME" >/dev/null
state=$(docker inspect -f 'exit code: {{.State.ExitCode}}, OOMKilled: {{.State.OOMKilled}}' "$NAME")
echo "$state"
echo "\$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records $IMAGE whykilled why"
docker run --rm -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" whykilled why
echo "\$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records $IMAGE whykilled list"
docker run --rm -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" whykilled list

title "5. An OOM kill of the whole container, as the kubelet sets it up on cgroup v2"
echo "\$ docker rm job"
docker rm "$NAME" >/dev/null
echo "\$ docker run -d --name job --privileged --memory=256m --memory-swap=256m \\"
echo "      -v records:/records -e WHYKILLED_DIR=/records $IMAGE sh -c \\"
echo "      'echo 1 > /sys/fs/cgroup/memory.oom.group; exec whykilled run -- python leak.py 2'"
docker run -d --name "$NAME" --privileged --memory=256m --memory-swap=256m \
    -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" sh -c \
    'echo 1 > /sys/fs/cgroup/memory.oom.group; exec whykilled run -- python leak.py 2' >/dev/null
docker wait "$NAME" >/dev/null
echo "\$ docker logs --tail 2 job"
docker logs --tail 2 "$NAME"
state=$(docker inspect -f 'exit code: {{.State.ExitCode}}, OOMKilled: {{.State.OOMKilled}}' "$NAME")
echo "$state"
echo "\$ docker run --rm -v records:/records -e WHYKILLED_DIR=/records $IMAGE whykilled why"
docker run --rm -v "$VOLUME:/records" -e WHYKILLED_DIR=/records "$IMAGE" whykilled why
