#!/usr/bin/env bash
set -uo pipefail

mode="${1:-1}"
runs="${RUNS:-30}"
bin="$PWD/build/cuda_alignment"
export HITS_DUMP=/dev/null

run() {
    printf '%s\n' Fruit_Fly_Protein_Final finalInput "$mode" "$1" 0 | "$bin" |
        grep -o 'Total runtime: [0-9.]*' |
        awk -v total_only="${TOTAL_ONLY:-0}" '{t = $3; if (!total_only) printf "%.4f ", t - prev; prev = t}
            END {printf "%.4f\n", prev}'
}

for frame in ${FRAMES:-3 6}; do
    run "$frame" > /dev/null
    for ((k = 0; k < runs; k++)); do
        run "$frame"
    done | python3 -c '
import statistics as st, sys
rows = [list(map(float, l.split())) for l in sys.stdin if l.strip()]
names = [f"read {k + 1}" for k in range(len(rows[0]) - 1)] + ["total"]
for i, r in enumerate(rows, 1):
    print(f"bench f{sys.argv[1]} run {i}: " + " ".join(f"{n}={v:.4f}" for n, v in zip(names, r)) + " ms")
for k, name in enumerate(names):
    v = [r[k] for r in rows]
    print(f"bench f{sys.argv[1]} {name}: n={len(v)} mean={st.mean(v):.3f} median={st.median(v):.3f} "
          f"sd={st.stdev(v) if len(v) > 1 else 0:.3f} min={min(v):.3f} max={max(v):.3f} ms")
' "$frame"
done
