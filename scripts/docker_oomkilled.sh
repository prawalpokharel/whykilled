#!/bin/sh
# docker_oomkilled.sh [CONTAINERS]
#
# How often does Docker miss an out-of-memory kill? Starts containers whose only process takes
# memory until the kernel kills it at the limit, and asks `docker inspect` about each. The count
# of these kills in /proc/vmstat shows that there was one for each. whykilled has no part in it.
# The output of three GitHub Actions machines is in recorded/docker_oomkilled.log.
set -eu
containers=${1:-120}
image=python:3.12-slim
name=whykilled-oomkilled-$$
fill='x = []
while True:
    x.append(bytearray(b"x") * (16 << 20))'

machine() { docker run --rm "$image" "$@"; }
kills() { machine sed -n 's/^oom_kill //p' /proc/vmstat; }

echo "Docker $(docker version --format '{{.Server.Version}}') on Linux $(machine uname -r)"
before=$(kills)
killed=0 seen=0 missed=0
i=0
while [ "$i" -lt "$containers" ]; do
    i=$((i + 1))
    code=0
    docker run --name "$name" --memory=128m --memory-swap=128m "$image" python -c "$fill" || code=$?
    said=$(docker inspect -f '{{.State.OOMKilled}}' "$name")
    docker rm "$name" >/dev/null
    if [ "$code" -eq 137 ]; then killed=$((killed + 1)); fi
    if [ "$said" = true ]; then seen=$((seen + 1)); else missed=$((missed + 1)); fi
done
echo "containers with a memory limit of 128 MiB: $containers"
echo "ended with exit code 137: $killed"
echo "out-of-memory kills that the machine counted meanwhile: $(($(kills) - before))"
echo "docker inspect says OOMKilled true: $seen, false: $missed"
