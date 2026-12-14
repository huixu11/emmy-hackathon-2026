> **This submission: `ptxc`, a Kernel IR -> PTX compiler.** The organizers' task description
> follows this box.
>
> **In one minute**
>
> ```
> kernel.ir.json -> kernel.py -> lower.py ----------------------------> cse.py -> vectorize.py -> PTX
>   + meta.json     load the IR   one visit_ per IR statement            drop       merge loads
>                                 loops.py       each loop's shape        repeated   into .v2/.v4
>                                 index.py       addresses                rcp/div/
>                                 facts.py       ranges and divisors      sqrt
>                                 fmath.py       exp, tanh, sin, pow ...
>                                 dtypes.py      f16, bf16, f64, ints
>                                 tensorcore.py  mma.sync, ldmatrix
> ```
>
> 1. `compile.py` reads one Kernel IR file and walks it once, top to bottom. Every IR statement
>    kind has one `visit_` method that writes its PTX, and each IR line goes into the PTX as a
>    comment above the instructions that implement it.
> 2. It works out what it can before the kernel runs. Every integer's range and divisors give
>    loop trip counts (the loop unrolls), alignment (four loads become one `.v4`) and tests that
>    always hold (they are dropped).
> 3. The same parts build all five categories: nothing is special-cased per problem.
>
> | | |
> |---|---|
> | correct | 15/15 open problems, 332/332 and 23/23 generated ones, on the GPU runner |
> | fast kernels | 0.84x the time of Emmy's own CUDA over the f32 problems, 0.54x on attention; none of the 336 problems with a reference time is more than 3% slower |
> | fast compiler | milliseconds: a median of 3 to 4 ms per open-problem kernel, 4 ms over all 382, about 2 s at most; a run of `compile.py` is mostly Python starting and importing emmy, 0.3 to 0.4 s |
> | broad | the 5 categories; f32, f16, bf16, f64, i32, i64 and bool; gather, embedding, conv1d and the data-movement ops; `cp.async` copies; tensor cores (`mma.sync`, `ldmatrix`) |
>
> **After the hackathon (December 2026).** The organizers'
> [write-up](https://kernelspace.substack.com/p/can-you-beat-nvcc-with-a-rust-ptx) names the two
> winning compilers and what made them fast: work shared across the lanes of a warp, and
> attention re-tiled. Both compilers are public, and so now is the organizers' hidden set
> (`problems/hidden`, 11 problems). ptxc has taken what made them fast (`ptxc/lanes.py`) and
> has been raced against both, on one GPU in one run:
>
> | on an NVIDIA L40S | ptxc as submitted | ptxc now | winner 1 | winner 2 |
> |---|---|---|---|---|
> | problems passed, of 358 | 358 | **358** | 357 | 249 |
> | time / reference, the 11 hidden problems | 0.97x | **0.78x** | 0.80x | 0.84x |
> | time / reference, the 32 f32 attention problems | 0.55x | **0.13x** | 0.14x | 0.27x |
> | time / reference, the 149 f32 problems | 0.86x | **0.62x** | 0.64x | 0.75x |
> | `h_a1_attention_96` (hidden set) | 56.5 us | **5.6 us** | 6.7 us | 11.6 us |
> | `h_m1_matmul_256` (hidden set) | 5.4 us | **4.8 us** | 5.6 us | 5.4 us |
> | `a01_attention` | 41.7 us | **4.2 us** | 6.1 us | 3.9 us |
> | `w_a_512x64` | 199.9 us | **11.5 us** | 25.9 us | 34.2 us |
>
> Against winner 2 ptxc is ahead overall (0.82x its time over the f32 problems it passes).
> Against winner 1 it takes 0.96x the time over the f32 problems: of the 35 that take over
> 4.5 us it is faster on 17, slower on 2 (`m01_matmul_512` by 10%, `x_a_cross` by 7%) and
> within 3% on 16. It got there in two rounds. Before the first, winner 1 was 1.4x faster
> on attention. After it the two were level overall, with winner 1 ahead on 16 kernels. The
> second went through those 16, with every change raced on all 358 problems and kept only
> if none got slower. The 358 problems are 347 of this repository's own and the 11 hidden ones; the
> organizers' own figures are over 257 tests they have not published, on an RTX 5090.
> See DESIGN.md, [Head to head with the winners](DESIGN.md#head-to-head-with-the-winners).
>
> What changed in the compiler:
>
> * In a block of keys each lane computes the scores of one key and the lanes pass them on;
>   the softmax is updated once a block; a Tile's cells are numbered so that a row fills a
>   warp, with lanes left idle or the row in two parts where it has 22 or 11 cells; keys
>   stored by rows are read by several lanes each.
> * Outside attention: a long sum's threads take runs of 4 neighbours; a small halving tree
>   is folded in registers; softmax takes one exp where it took two; a launch's idle
>   threads join the cells; a tiled matmul computes two patches a thread on half its block.
> * `.minnctapersm 1` for launches of a few blocks, and of up to 128 where lanes share work.
> * `--disable block+split+deal+chains+spread` keeps every output bit of the IR's order;
>   the other rewrites change none.
> * `ptxsim/`, a PTX simulator that runs every kernel without a GPU and reports races, reads
>   outside a buffer and registers read before written. It found two reads outside a buffer
>   that the GPU never showed, both fixed. All 393 kernels pass in it.
> * `tools/gpu_runner.py`, which runs and times the problems on a GPU rented from Modal, now
>   the hackathon's runner is gone, and races several compilers on one GPU.
> * `compile.py --disable name` to switch each rewrite off, and a fallback: a rewrite that
>   fails on a kernel is left out instead of failing the kernel.
>
> Everything below this paragraph, and the tables of TIMINGS.md but the last two sections, is
> the hackathon's state on the organizers' RTX 5090.
>
> **Run it**
>
> ```bash
> git clone https://github.com/huixu11/emmy-hackathon-2026 && cd emmy-hackathon-2026
> pip install emmy-ml==0.3.11 numpy requests
> python compile.py problems/r04_row_sum/k_sum_1_reduce.ir.json > r04.ptx   # IR in, PTX out
>
> python -m unittest discover -s tests      # offline: all 393 kernels compile, deterministically
> python tools/run_problems.py               # the 15 open problems on the GPU runner: 15/15
> python tools/run_problems.py --dir tests/problems   # 332 more, all categories and dtypes: 332/332
> python tools/run_packed.py                 # 23 bf16 / bool problems (packed, see below): 23/23
> python tools/run_problems.py --iters 100   # median of 100 launches, as DESIGN.md reports
> ```
>
> The four `run_` lines need the hackathon's GPU runner, which is gone. Without it:
>
> ```bash
> python tools/simulate.py                   # no GPU: the 15 open problems in the simulator
> python tools/simulate.py --dir tests/problems --jobs 4
> python tools/simulate.py --dir problems/hidden         # the organizers' hidden set
> pip install modal nvidia-cuda-nvcc-cu12 && modal token new    # a GPU from Modal (an L40S)
> modal run tools/gpu_runner.py --iters 100                      # the 15 open problems, timed
> modal run tools/gpu_runner.py --dir tests/problems --compiler compile.py,tools/reference.py --rounds 2 --iters 100
> ```
>
> The offline tests also assemble every module with `ptxas` when it is on `PATH` or named by
> `$PTXAS` (`pip install nvidia-cuda-nvcc-cu12` provides one under
> `site-packages/nvidia/cuda_nvcc/bin/`). Without `--iters`, the times shown are one cold launch.
>
> **What to look for**
>
> * **All five categories, one lowering.** `compile.py` + `ptxc/`; emmy only loads the IR
>   (`Graph.from_dict`). One `visit_<Statement>` per IR statement (`ptxc/lower.py`).
> * **Data types** (`ptxc/dtypes.py`): f32, f16, bf16, f64, i32, i64 and bool, in loads, stores,
>   arithmetic, reductions and conversions. 16-bit floats round once per op, as torch does;
>   integer `//` and `%` round toward minus infinity, as torch does (Emmy's own CUDA truncates).
>   Every open problem also runs with all its inputs in f16, bf16, f64 or i32, and every
>   attention and reduction problem in f16 and f64 (`c_*`). f64 is computed in f32 by default,
>   as Emmy's own CUDA computes it: sm_89 GPUs run f64 at 1/64 of the f32 rate, and its
>   `cvt.rn.f32.f64` too, so in loops three f64 reads in five are rounded to f32 in integer
>   instructions instead, to the same bits (subnormals, inf and NaN included).
>   `python compile.py --exact-f64 ...` (or `PTXC_EXACT_F64=1`) computes in f64 instead.
> * **Tensor cores** (`ptxc/tensorcore.py`): `mma.sync.aligned.m16n8k16` on f16 and bf16,
>   `ldmatrix` (x4, x2.trans, x4 and x4.trans pairs, x2), tiles staged by `cp.async` into
>   XOR-swizzled shared memory (B32, B64, B128, B128@k), fragments read from global memory with
>   row clamping and K zero-fill for odd shapes (as 32-bit words where aligned), fused epilogues (bias, relu) and split-K.
>   **f16 attention on tensor cores**: q @ k.T and p @ v as mma, the online softmax in between
>   on the C fragments (row max and sum by `shfl.sync.bfly` across the 4 lanes of a row, the
>   causal mask as `setp` + `selp` on each element's row and column, `cvt.rn.f16x2.f32` to turn
>   the f32 scores into the next mma's A operand).
> * **Copy engine:** `cp.async` (`.cg` 16 B and `.ca` 4/8 B), commit and wait groups, multi-stage
>   rings, shared pools over 48 KB. TMA and `wgmma` are not implemented: TMA needs a tensor map
>   built on the host, which the runner cannot pass, and `wgmma` needs sm_90a (the runner is an
>   RTX 5090, sm_120). An IR that uses them stops the compiler with a message.
> * **Optimizations**, each measured (DESIGN.md): trip-count unrolling, vector loads and stores,
>   division by constants without a divide, `.maxntid`, next-key prefetch and one fma per update
>   in attention, accumulators that always hold equal values computed once, scalar constants as
>   immediates, `pow` specialized to its exponent, a common-subexpression pass for what
>   ptxas will not merge (`rcp.rn`, `div.rn`, `sqrt.rn`), f64 reads split between the f64
>   unit and the integer ALUs, and mma fragments read from global memory as 32-bit words.
> * **Exact f32 math**: explicit `.rn` rounding, so pointwise results match numpy bit for bit; our
>   own `exp`, `log`, `tanh`, `erf`, `sin`/`cos`, `pow` with measured accuracy (DESIGN.md).
> * **Never wrong PTX silently**: anything unsupported stops with a one-line error and exit code 1.
>
> **Results.** 15/15 open problems, 332/332 in `tests/problems`, 23/23 in `tests/problems_packed`.
> Kernels take 0.84x the time of Emmy's own CUDA (the `.ref.cu`, compiled with NVRTC) over the 147 f32
> problems with a reference time, 0.54x on attention; 1.00x on the dtype problems and on the 9
> tensor-core matmuls, 0.79x on the 9 f16 attention problems, 0.78x on the attention and reduction
> problems in f16 and f64 (f64 attention 0.60x), 1.00x on the 24 problems of ops no other problem
> uses. None of the 336 problems with a reference time is more than 3% slower. Every problem is listed in [TIMINGS.md](TIMINGS.md).
>
> **Tests and examples**
>
> | where | what |
> |---|---|
> | `tests/test_compiler.py` | offline unit tests (`python -m unittest discover -s tests`) |
> | `tests/problems/` | 332 problems from `tests/expressions_variants.py`, `tests/expressions_cross.py` and `tests/expressions_ops.py` via `tools/generate.py`: new shapes, ops, dtypes (`d_*`), tensor-core matmuls (`t_m_*`), f16 attention (`t_s_*`), the open problems in f16, f64 and i32 and the attention and reduction problems in f16 and f64 (`c_*`), and the ops no other problem uses: gather, embedding, index_select, conv1d, cat, stack, roll, transpose, tril/triu, and the comparisons and bool combines (`u_*`) |
> | `tests/problems_packed/` | bf16 and bool problems, the open problems in bf16 among them: the runner cannot allocate those buffers, so `tools/run_packed.py` passes them as int32 words |
> | `examples/compiled/` | seven kernels' IR next to our PTX, with notes on what to look for |
> | `tools/pow_sweep.py` | `pow` on 27 exponents and the special values, against C's `pow` |
> | `ptxsim/`, `tools/simulate.py` | a PTX simulator: every problem without a GPU, with checks for what a GPU leaves undefined |
> | `tools/gpu_runner.py`, `tools/reference.py` | the problems on a GPU rented from Modal; several compilers raced in one container; Emmy's CUDA through NVRTC as the yardstick |
>
> [DESIGN.md](DESIGN.md) explains how each IR statement becomes PTX, and why; [TIMINGS.md](TIMINGS.md)
> has every problem's time against the reference.

# Emmy Hackathon — write a PTX compiler for Kernel IR

Emmy (github.com/cloudrift-ai/emmy) compiles PyTorch to CUDA C++ and builds it with `nvcc`.
**Your task: write a compiler that takes Emmy's Kernel IR and emits PTX directly**, skipping the
CUDA C++ step. `ptxas` turns PTX into the same GPU binary ~19× faster than the full `nvcc`
pipeline — Emmy's autotuner compiles thousands of kernel variants, so that middle step matters.

You do **not** need a GPU. A hosted runner at `http://runner.riftstack.ai:48701` (the default in `submit.py`) compiles
your PTX with `ptxas`, executes it on real hardware, and tells you whether the output is correct. See [docs/API.md](docs/API.md).

## Requirements

- **Python 3.12 or newer.** The Kernel IR only deserializes through Emmy's own classes:

  ```bash
  pip install emmy-ml==0.3.11       # no torch, no CUDA, no GPU needed
  ```

  This alone reads every problem IR. Torch is **not** needed — it is only required to
  *generate* new IRs from PyTorch expressions, which is optional.

- Your submission is a **program**, not PTX files. It must run as:

  ```bash
  python compile.py path/to/kernel.ir.json > out.ptx
  ```

  This contract matters: submissions are evaluated against a **hidden set** of Kernel IRs in the
  same categories as the open problems. Hardcoding the open set scores nothing.

## Five-minute start

```bash
git clone https://github.com/cloudrift-ai/emmy-hackathon-2026 && cd emmy-hackathon-2026
pip install emmy-ml==0.3.11 numpy requests   # no torch needed
python submit.py r01_array_sum examples/k_sum_1_reduce.ptx    # see a pass
python submit.py p00_scalar_add examples/k_sum_1_reduce.ptx   # wrong entry: a clean failure
python submit.py p00_scalar_add --compiler compile.py         # your compiler, once you have one
```

Then open `problems/p00_scalar_add/` and look at three files:

| file | what it is |
|---|---|
| `*.ir.json` | the Kernel IR — **the input to your compiler** |
| `*.ir.txt` | the same IR, pretty-printed for reading |
| `*.ref.cu` | Emmy's generated CUDA C++ — the reference answer, in a different target language |

Load an IR in Python:

```python
import json
from emmy.compiler.graph import Graph
g = Graph.from_dict(json.load(open("problems/r01_array_sum/k_sum_1_reduce.ir.json")))
body = g.nodes["sum_1"].op.body     # a tree of typed statements: Tile, StridedLoop, Load, ...
```

Your compiler walks that tree and prints PTX. Start with the common node kinds in the short table —
see [TASK.md](TASK.md) for the categories and the node-by-node translation table.

## The problems

15 open problems in 5 categories, easy → hard: **pointwise → reductions → matmul → fused →
attention-like**. Each is a folder under `problems/` with the IR, the reference, a launch
descriptor (`meta.json` — you never guess grid/block), and expected outputs (`expected.npz`).

**MVP: your compiler passes categories 1 and 2.** See [MVP.md](MVP.md).

Problems are scheduled for `sm_89`, and the runner is an **RTX 5090 (`sm_120`)**, where PTX written for `sm_89`
runs unchanged; [problems/PROVENANCE.md](problems/PROVENANCE.md)
says how they were generated and checked. The hidden evaluation set contains more problems of the *same kinds* —
different shapes and ops, no surprise concepts.

**The hidden set is now public.** Since the event has ended, its 11 problems are in `problems/hidden/`, in the
same format as the open ones; `submit.py` finds them by name (for example `python submit.py h_p1_sub out.ptx`).

## Submitting

Submit at [riftstack.ai/hackathon/submit](https://riftstack.ai/hackathon/submit) before
**23:59 AoE on Tuesday, October 27**. A submission is:

- a **public GitHub repository** with `compile.py` at its root, runnable as
  `python compile.py path/to/kernel.ir.json > out.ptx`;
- a **video of 3 to 5 minutes** in which you walk through your compiler in your own voice
  (YouTube, Vimeo or Google Drive, shared so that anyone with the link can watch it).

Teams of up to three submit once and list every member. You can submit again until the
deadline; we review your latest entry. AI coding assistants are allowed, but your video has to
show that you understand how your compiler works — an entry where the understanding seems to
have been handed to an AI is not eligible for a prize.

## How compilers are evaluated

We run your `compile.py` on every kernel of the **hidden set** — the same five categories as the
open problems, with different shapes and ops — then assemble the PTX with `ptxas`, run it on the
runner's GPU under each problem's `meta.json` launch, and compare the outputs with the expected
ones within the problem's tolerance. This is the pipeline `submit.py --compiler` runs, so passing
the open set that way is the best preparation. Keep compiling to seconds per kernel: a time
limit may apply.

1. **Correctness on the hidden set, by category.** Passing categories 1 and 2 is the bar
   ([MVP.md](MVP.md)); each further category is what sets submissions apart.
2. **Code review** of your compiler is the first tiebreak. The IR → PTX lowering has to be your
   own — see the rule in [TASK.md](TASK.md).
3. **Speed** of the generated kernels is the last tiebreak.

The video decides prize eligibility, as described above.

## Repo map

```
problems/     the open set (15 problems); the hidden set (11) is in problems/hidden/
examples/     hand-written PTX with comments mapping each block back to the IR
submit.py     one-command test: compile + run + check against expected outputs
docs/API.md   the runner API, if you want to call it directly
tools/        how the problems were generated (emmy compile -c ... --ir cuda)
TASK.md       the task, the categories, the CLI contract
MVP.md        the minimum bar
```
