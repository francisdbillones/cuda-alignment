#!/bin/bash
# cpptools passes -xc++ for nvcc compile commands; clang must parse .cu/.cuh as CUDA.
cuda=0
for a in "$@"; do
    case "$a" in *.cu | *.cuh) cuda=1 ;; esac
done
args=()
for a in "$@"; do
    if [ "$cuda" = 1 ] && [ "$a" = -xc++ ]; then a=-xcuda; fi
    args+=("$a")
done
exec /opt/clang-tidy/bin/clang-tidy "${args[@]}"
