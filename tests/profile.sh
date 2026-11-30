#!/usr/bin/env bash
set -uo pipefail

mode="${1:-1}"
skip="${NCU_SKIP:-0}"
count="${NCU_COUNT:-2}"
bin="$PWD/build/cuda_alignment"
out=/content/profile
mkdir -p "$out"
printf '%s\n' Fruit_Fly_Protein_Final finalInput "$mode" 6 0 > "$out/bench.in"
export HITS_DUMP=/dev/null

find_tool() { command -v "$1" || ls /usr/local/cuda/bin/"$1" /opt/nvidia/*/bin/"$1" /opt/nvidia/*/*/bin/"$1" 2>/dev/null | head -1; }

echo '== nsys (bench, f6)'
nsys="$(find_tool nsys)"
if [ -n "$nsys" ]; then
    "$nsys" profile -t cuda -f true -o "$out/prof" bash -c "'$bin' < '$out/bench.in' > /dev/null" > /dev/null 2>&1
    "$nsys" stats -q -r cuda_gpu_kern_sum,cuda_gpu_mem_size_sum,cuda_gpu_mem_time_sum,cuda_api_sum \
        "$out/prof.nsys-rep" 2>&1 || "$nsys" stats -q -r gpukernsum,gpumemsizesum,gpumemtimesum,cudaapisum \
        "$out/prof.nsys-rep" 2>&1
else
    echo 'nsys not found'
fi

echo "== ncu (bench, f6, skip $skip, count $count)"
ncu="$(find_tool ncu)"
if [ -n "$ncu" ]; then
    "$ncu" --target-processes all --launch-skip "$skip" --launch-count "$count" \
        --section SpeedOfLight --section Occupancy --section LaunchStats \
        --metrics smsp__thread_inst_executed_per_inst_executed.ratio,dram__bytes_read.sum,dram__bytes_write.sum \
        bash -c "'$bin' < '$out/bench.in' > /dev/null" 2>&1 | grep -v '^==PROF==' | grep -v '^==WARNING=='
else
    echo 'ncu not found'
fi
