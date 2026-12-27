#!/bin/sh
# keeps.sh WHYKILLED...: does --keep spare the runs behind a link, when the path has .. in it?
for W in "$@"; do
    D=$(mktemp -d); mkdir -p "$D/shared/work" "$D/home/deep"
    ln -s "$D/home" "$D/shared/results"; ln -s "$D/home/deep" "$D/shared/into"
    echo "== $W"
    for i in 1 2 3; do "$W" run --dir "$D/home" -- true; done
    echo "runs of the user:                         $(ls "$D/home/whykilled-runs" | wc -l | tr -d ' ')"
    (cd "$D/shared/work" && "$W" run --keep 1 --dir ../results -- true)
    echo "after a run with --keep 1 --dir ../results:  $(ls "$D/home/whykilled-runs" | wc -l | tr -d ' ')"
    (cd "$D/shared/work" && "$W" run --keep 1 --dir "$D/shared/into/.." -- true)
    echo "after one with --keep 1 --dir into/..:       $(ls "$D/home/whykilled-runs" | wc -l | tr -d ' ')"
done
