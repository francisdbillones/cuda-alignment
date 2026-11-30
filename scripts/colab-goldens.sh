#!/usr/bin/env bash
set -uo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
targets="${1:-compare}"
hits_mode="${2:-1}"
gpu="${GPU:-T4}"
session="goldens-$(date +%s)"
work="$(mktemp -d)"

IFS=, read -ra tlist <<< "$targets"
for t in "${tlist[@]}"; do
    case "$t" in compare | hits | all | bench | profile) ;; *) echo "unknown target: $t" >&2; exit 2 ;; esac
done
has() { [[ ",$targets," == *",$1,"* ]]; }
[[ "$hits_mode" =~ ^[0-9]+$ ]] || { echo "hits mode must be a number" >&2; exit 2; }

quiet() { grep -v -E 'zoxide|_ZO_DOCTOR|ajeetdsouza|persists|^$|new version|colab update|enable_update_check'; }

created=0
cleanup() {
    if [ "$created" = 1 ] && [ "${KEEP:-0}" != 1 ]; then colab stop -s "$session" 2>&1 | quiet; fi
    [ "${KEEP:-0}" = 1 ] && [ "$created" = 1 ] && echo "session kept: $session"
    rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

data=(data/testProt.fasta data/testDNA.fasta data/ffsub_prot.fasta data/ffsub_dna.fasta)
if [ "$targets" != compare ]; then
    data+=(data/finalInput.fasta data/Fruit_Fly_Protein_Final.fasta data/Mouse_Crest_Protein_Final.fasta)
fi
(cd "$repo" && COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata -czf "$work/repo.tgz" CMakeLists.txt include src tests "${data[@]}") || exit 2

steps=""
{ has compare || has all; } && steps+="bash tests/compare.sh || rc=1"$'\n'
{ has hits || has all; } && steps+="bash tests/compare_hits_dump.sh $hits_mode || rc=1"$'\n'
has bench && steps+="RUNS=${RUNS:-30} TOTAL_ONLY=${TOTAL_ONLY:-1} bash tests/bench.sh $hits_mode || rc=1"$'\n'
has profile && steps+="NCU_SKIP=${NCU_SKIP:-0} NCU_COUNT=${NCU_COUNT:-2} bash tests/profile.sh $hits_mode || rc=1"$'\n'

cat > "$work/job.sh" <<EOF
export UPDATE_GOLDEN=${UPDATE_GOLDEN:-0}
rm -rf /content/r && mkdir -p /content/r && cd /content/r && tar xzf /content/repo.tgz || { echo EXIT=2; exit; }
nvidia-smi -L
if ! cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native > /content/build.log 2>&1 ||
    ! cmake --build build -j4 >> /content/build.log 2>&1; then
    tail -40 /content/build.log; echo EXIT=2; exit
fi
grep -E 'warning|error' /content/build.log
rc=0
$steps
tar czf /content/golden.tgz tests/golden
echo EXIT=\$rc
EOF

cat > "$work/start.py" <<'EOF'
import subprocess
subprocess.Popen('nohup bash /content/job.sh > /content/job.log 2>&1 &', shell=True)
print('started')
EOF

echo "starting $gpu session $session"
colab new -s "$session" --gpu "$gpu" 2>&1 | quiet | tail -1
created=1
colab usage 2>&1 | quiet | grep -i rate
colab upload -s "$session" "$work/repo.tgz" /content/repo.tgz 2>&1 | quiet | tail -1
colab upload -s "$session" "$work/job.sh" /content/job.sh 2>&1 | quiet | tail -1
colab exec -s "$session" -f "$work/start.py" 2>&1 | grep -v '^\[colab\]' | quiet

log="$work/job.log"
shown=0
while :; do
    sleep 20
    out=$(colab download -s "$session" /content/job.log "$log" 2>&1)
    if echo "$out" | grep -q 'Session .* not found'; then echo 'SESSION LOST'; exit 3; fi
    [ -f "$log" ] || continue
    total=$(wc -l < "$log")
    if [ "$total" -gt "$shown" ]; then
        tail -n +"$((shown + 1))" "$log" | head -n "$((total - shown))" | grep -v '^EXIT='
        shown=$total
    fi
    grep -q '^EXIT=' "$log" && break
done
rc=$(sed -n 's/^EXIT=//p' "$log" | tail -1)

if [ "${UPDATE_GOLDEN:-0}" = 1 ] && [ "$rc" != 2 ]; then
    colab download -s "$session" /content/golden.tgz "$work/golden.tgz" 2>&1 | quiet | tail -1
    tar xzf "$work/golden.tgz" -C "$repo" && echo "updated $repo/tests/golden"
fi
exit "$rc"
