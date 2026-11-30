# cuda-alignment

Notebook: https://github.com/francisdbillones/cuda-alignment/blob/main/notebook.ipynb


Final video: https://youtu.be/FuVXVOV9niw

## Final Report

Zhang's six-frame alignment algorithm aligns short DNA reads against reference proteins across all six reading frames, accounting for frameshifts.

By doing one protein alignment per warp, we can achieve ~400x speedup over a tiled matrix approach.

### AI Declaration

We used AI for writing of testing scripts, as well as to find CUDA documentation. We also used AI to generate visualizations.

### Benchmark Setup

|           |                              |
| :-------- | :--------------------------- |
| Machine   | Google Colab                 |
| OS        | Linux                        |
| CPU       | Intel Xeon @ 2.00GHz, 2 vCPU |
| GPU       | NVIDIA Tesla T4              |
| # of runs | 30                           |

### Program Output

![Fruit fly, CUDA, 6 frames, top 1](docs/program-output.png)

#### Table

Kernel time per run, summed over both reads (30 runs each).

| Version          | Frames |        Mean |      Median |      SD |         Min |         Max | Speedup (median) |
| :--------------- | :----: | ----------: | ----------: | ------: | ----------: | ----------: | ---------------: |
| Tiled kernel     |   3   | 8,989.33 ms | 8,987.78 ms | 8.74 ms | 8,975.61 ms | 9,010.37 ms |               1x |
| Tiled kernel     |   6   | 9,069.69 ms | 9,068.81 ms | 8.70 ms | 9,052.17 ms | 9,088.86 ms |               1x |
| Warp-per-protein |   3   |    22.15 ms |    20.84 ms | 2.56 ms |    19.83 ms |    28.40 ms |             431x |
| Warp-per-protein |   6   |    23.48 ms |    23.61 ms | 0.53 ms |    22.65 ms |    24.26 ms |             384x |

| Metric (fruit fly, 6 frames)              | Tiled kernel | Warp-per-protein |
| :---------------------------------------- | -----------: | ---------------: |
| Kernel launches per run                   |      408,852 |                1 |
| Host-to-device copied                     |  38,647.8 MB |           2.7 MB |
| Device-to-host copied                     |   6,440.4 MB |          0.26 MB |
| Grid x block                              |     5 x 1024 |        320 x 128 |
| Registers per thread                      |           48 |               59 |
| Achieved occupancy                        |       92.35% |           97.59% |
| SM throughput                             |        5.92% |           66.14% |
| Active lanes per warp instruction (of 32) |         8.12 |            24.10 |

### Methodology, AHA moments

#### Design methodology

##### 1. Original tiled approach

In Arceta et al.'s original work, they went with a tiled kernel-per-protein approach. Their main thesis was that, because
of the way that the alignment DP is structured, you can group the DNA x protein matrix into tiles, and launch a kernel per
antidiagonal of that tiled matrix, because each cell in that antidiagonal could be computed in parallel.

The main problem we found with that approach is that, while the parallelization is real, it did not lead to great
utilization of the GPU. Tiling reduces the kernel launches by an order of magnitude, but because their source code
only tested against DNA reads with lengths of ~150, the antidiagonals were only 5 tiles long at best, meaning that only
5 tiles were being computed in parallel at a time. On top of that, within the tile itself, it is also doing the same
antidiagonal approach, meaning that only ~8 of 32 threads per warp are being utilized on average. This led to a measured utilization of 5.92% SM
throughput, meaning that the kernel was only able to utilize the SMs to ~6% of their peak rate.

##### 2. Unit of work

In our project, we change the approach a little bit by restating the problem in a different way. We retain the original
"task": for a given (protein, read, strand) tuple, we find the best alignment of that strand against the protein. What changes
is how we distribute the task. In the original code, they dedicated the whole GPU to one task at a time, and did parallelization
within the task itself, by parallelizing the DP. In our approach, we dedicate only one warp to a task at a time.

##### 3. Warp

Within the warp, each lane is responsible for 5 rows. Because of the column dependency in the DP, we have to stagger each lane
by 1 column, so Lane 31 starts 31 "timesteps" after Lane 0. It looks like:

![Staggered wavefront: each lane is one column behind the lane above it](docs/wavefront.svg)

##### 4. Dependencies and inter-lane communication

Each cell (i, j) in the DP depends on:

1. (i - 3, j - 1) - exact match
2. (i - 2, j - 1), (i - 4, j - 1) - frameshift
3. (i - 3, j) - deletion
4. (i, j - 1) - insertion

We also noticed that the original kernel kept track of the entire scoring, insertion, and deletion matrices, even though it was reproducing
those exact matrices via the CPU path after the top hits had been produced. There is no point to storing all the matrices, as the DP only requires
that the previous 5 antidiagonals be stored at a time.

Since our approach is staggered by column, on a per-lane basis we only need to store the previous column as well as a few rows of the current one.
The way we do this is that, on each timestep, we do `__shfl_up_sync` on two buffers that fit the previous column as well as the current one. This
shuffle is synchronous, so each lane in the warp has to wait until the other lanes reach it in order for it to be executed.

This leads to no memory pressure whatsoever, even though we are now tracking DP state for thousands of tasks in parallel, as the state lives
within the warp's registers.

##### 5. Data layout and load balance

To represent a task, we wrote a `Tasks` struct that contained all the tasks with all
the strands of a read as well as all the proteins to test against, so that it can be passed
to the kernel once. The struct is:

```cpp
struct Tasks {
    const std::int8_t* blosum; // just the scoring matrix, gets copied into shared memory
    const std::int8_t* codons; // codons of every strand of every dna read, concatenated
    const int* codon_off;      // offsets for each (read, strand)
    const int* n;              // lengths of each dna read
    const std::int8_t* prots;  // all proteins concatenated, longest first
    const int* off;            // offsets for each protein
    const int* len;            // lengths of each protein
    Hit* out;                  // the best "hit" of each task
    int* next;                 // index of the next unclaimed task
    int num_tasks;             // no. of tasks, which is proteins * reads * strands
    int strands;               // 1 for 3 frame, 2 for 6 frame
    int reads;                 // no. of reads
};
```

Each warp "claims" a task by `atomicAdd`-ing to `next` (which guarantees that the warps
only claim each task once) and then reading the task data at the correct offset.

We sorted by longest protein first, because the kernel is O(n) with respect to protein
length, so finishing the longest proteins first means that the GPU can be busy for longer. If
we did it the other way around, there would be a long tail of the longest proteins still being
worked on by their few respective warps.

##### 6. Output and traceback

Since we don't store the matrices, the kernel can't do traceback. It only finds each task's best cell. We pass the
best cell to the CPU, which recomputes the scoring matrices from scratch, which we then use to print the best
alignment.

##### 7. Limitations

The original paper talked about short DNA reads, and they only tested against short DNA reads. However, their tiling
kernel could support DNA reads of any length. Ours doesn't, because it would add complexity that wouldn't benefit us as
we would have nothing to compare against for the original implementation.

To be more specific, our kernel only supports DNA reads of up to 160 nucleotides, as we fixed each lane to 5 rows, and
32 lanes in a warp. However, this is not a fundamental limitation. We hypothesize that it would be relatively easy to extend
the DNA read length by having multiple warps.

#### Testing methodology

##### 1. Correctness: golden outputs

Our goal was to make the program faster without changing what it outputs, so before touching anything, we ran the original code and saved its outputs as goldens. The only times we regenerated goldens were for the bug fixes listed in the mid milestone update.

We check two kinds of goldens:

- **Program output**: the full printed output (protein IDs, scores, positions and the alignments
  themselves).
- **Per-protein hits**: setting the `HITS_DUMP` environment variable makes the program write
  `read protein score i j reverse` for every protein, not just the top 5

The second check exists because the first one only shows the top 5, so the kernel could
get the score of any other protein wrong and still pass as long as the ranking didn't change.

##### 2. Tie-breaking

In the tiled kenrel, when two cells tie for the best score, `best_cell()` keeps the first one it finds in row-major order.
Our kernel visits cells in a staggered order across lanes, so it's a different traversal order, which could lead to different
"best cell"s. We made the kernel compare `(score, i, j)` explicitly, so that we could have the same row-major behavior.

##### 3. Running on the T4

None of us have a local NVIDIA GPU, so testing and benchmarking was done on a Colab T4. We automated it via the
`scripts/colab-goldens.sh` script, which packs the source, tests and datasets, starts a T4 session, builds there,
runs the selected tests (goldens, hit dump, benchmark, or profiling), streams the log back, and downloads regenerated goldens if requested.
This let us conveniently run tests after every change.

##### 4. Performance measurement

- **Timing:** the reported time is scoring time only. CUDA mode measures the kernel with CUDA events (`GpuTimer`);
  sequential mode measures `scoring_cpu` with `std::chrono::steady_clock`. File parsing and printing are excluded.
- **Repetitions:** `tests/bench.sh` does 1 warm-up run, then 30 timed runs per frame mode, and reports the mean,
  median, standard deviation, minimum and maximum. The warm-up time is because of Google Colab's GPUs not running
  at their normal clock speed until heavy stress.
- **Profiling:** `tests/profile.sh` runs `nsys` for the kernel and memory-transfer timeline, and `ncu` for SM
  throughput, occupancy, launch statistics, warp execution efficiency (active lanes per instruction) and DRAM
  traffic.
- **Throughput:** we report giga cell updates per second (GCUPS), the standard metric for DP alignment

#### AHA Moments

##### 1. How you structure a problem is very important

The kernel does the exact same DP as the original, we just changed what gets parallelized. The original authors paralleized inside one alignment, which only ever has about 5 tiles of work available at a time for a 150 nt read. We parallelized across proteins, which has thousands. That single change brought our SM throughput from 5.92% to 66.14%, active lanes per warp instruction from 8.1 to 24.1, and kernel time from 9 seconds to 20.84 ms for 3 frames, a 431x speedup.

The same thing showed up on a smaller scale with task ordering. Shortest-first leaves the longest proteins for last, with only a few warps working through them while the rest of the GPU sits idle. Changing it to longest-first does not change the result at all, just how the hardware is used.

##### 2. High occupancy is not perfect

The tiled kernel had 92.35% occupancy which is a lot higher than what we expected. However, its
SM throughput was 5.92%. That means that most of the time they were idle or running with only ~8
of their 32 lanes active. Just because the warps were resident on the SMs does not mean they were doing any useful work.

##### 3. Recomputing can be cheaper than storing

The original kernel tracked all the matrices for every protein and copied them back to the host, but only the top 5 hits were ever used. Since we want to align against thousands of proteins at once, it's better to minimize the state (thereby reducing memory pressure) and recompute the full traceback later. Device-to-host traffic went from 6,440.4 MB to 0.26 MB.

### Conclusion

We built on top of Zhang's six-frame DP by following the exact same algorithm, but only changing how the work is split up. Instead of parallelizing within alignments, we parallelize across alignments. We checked the outputs against the outputs from the original code, both the printed output and the per-protein hits, to verify that they match exactly. On a T4, kernel time dropped from about 9 s to about 21-24ms, a 431x speedup for 3 frames and 384x for 6 frames.

The biggest gains came from making sure the GPU had enough work, not copying redundant data, and reducing the number of kernel launches. The main limitation, however, is that our kernel only handles DNA reads of up to 160 nt. Supporting longer reads by giving each task several warps should be the next step.

### Mid Milestone Update

Short summary (Mid Milestone Update):

As of November 13, 2026, we have accomplished:

- **Milestone #1:** Baseline porting of [Arceta et al.](https://github.com/Shiray427/Zhangs-Six-Frame-in-CUDA) to Linux on Colab, and sequential C baseline implemented and validated
- **Milestone #4:** Unit testing, bug hunting and finalizing
- **Milestone #5:** Testing of correctness, performance, and speedup metrics

We are moving Milestone #2 (thread-per-task CUDA kernel) to after the project update, because we determined that doing Milestones #4 and #5 first will make Milestone #2 easier to do. A much more passionate explanation is available in the video.

A summary of our changes:

- Refactored the codebase to be cross-platform compatible
- Restructured the codebase heavily, to isolate responsibilities
- Fixed bugs, 3 of which have to do with program correctness

Those 3 bugs were:

- The program hardcoded the size of the protein database, meaning that if the provided file was bigger than that size it would ignore the latter part of the file
- The program only printed alignments for DNA read 0, even though it was computing alignments for all provided DNA reads
- The program doubly-counted strands in six-frame mode

We pointed out just these bugs because they meant that our code output is now not 1:1 with the original codebase, even though our original goal was to just speed up the program and not affect its behavior. We are more than happy to communicate with the original authors in case these were in fact wrong.

**Short Video regarding mid milestone update:**

https://youtu.be/7j1b1YhDKds

### Proposal

https://github.com/francisdbillones/cuda-alignment/blob/main/proposal.pdf

#### Short Video Pitch

https://youtu.be/tV8orLYLfi4

### Building

```sh
cmake -S . -B build
cmake --build build --config Release
```
