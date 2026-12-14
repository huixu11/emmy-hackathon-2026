# ptxc: Kernel IR to PTX

`compile.py` reads one Emmy Kernel IR file and prints a PTX module:

```bash
python compile.py problems/r04_row_sum/k_sum_1_reduce.ir.json > out.ptx
python compile.py --exact-f64 path/to/kernel.ir.json > out.ptx   # f64 in f64 (default: in f32)
python tools/run_problems.py                     # the 15 open problems on the GPU runner
python tools/run_problems.py --dir tests/problems   # 332 extra hidden-set-style problems
python tools/run_packed.py                       # 23 with bf16 or bool buffers
python -m unittest discover -s tests             # offline: every kernel compiles
python tools/simulate.py                         # offline: run the PTX in ptxsim, with its checks
python tools/simulate.py --dir problems/hidden   # the organizers' hidden set, published after the event
modal run tools/gpu_runner.py --iters 100        # a rented GPU, now the hackathon's runner is gone
```

Results on the runner (RTX 5090): **15/15 open problems**, all five categories, **332/332** of
the extra problems in `tests/problems` and **23/23** in `tests/problems_packed`. Beyond f32,
the compiler handles f16, bf16, f64, i32, i64 and bool values ([Data types](#data-types-dtypespy)),
and f16 / bf16 matmuls and f16 attention on tensor cores ([Tensor cores](#tensor-cores-tensorcorepy)). Pointwise
f32 outputs match numpy bit for bit. Kernel speed is on par with Emmy's own CUDA path or
better: a geometric mean of 0.84x its time over the 147 f32 problems that have a reference
time (see [Performance](#performance)).

Since the hackathon the compiler has gained [lane sharing](#lanes-that-share-work-lanespy): the
lanes of a warp compute each attention score once between them, and update the softmax once
for a block of keys. On an NVIDIA L40S the 32 f32 attention problems take 0.13x the
reference's time, against 0.55x for the submission. Raced against the two winning compilers
on 358 problems, the organizers' hidden set among them, ptxc passes all 358 and takes 0.96x
the first winner's time over the f32 problems and 0.82x the second's: of the 35 f32
problems over 4.5 us it is faster than the first winner on 17 and slower on 2
([Head to head with the winners](#head-to-head-with-the-winners)).

The translation is ours end to end. Emmy is used only to deserialize the IR (`Graph.from_dict`);
nothing goes through Emmy's renderer, `nvcc`, or another compiler.

## Pipeline

```
kernel.py   load      IR json -> typed KernelOp body; buffers (shape, dtype); meta.json launch
lower.py    plan      lay out every shared array (static symbols, or one dynamic pool > 48 KiB)
            prologue  ld.param + cvta.to.global for each parameter, in meta.json's arg_order
            walk      one visit_<Statement> per IR statement, emitting PTX as it goes
loops.py              each loop unrolled, counted or prefetching (methods of the same walk)
lanes.py              work a warp's lanes repeat, done by one lane and passed on; cold blocks
jam.py      rewrite   (before the walk) a tiled matmul's threads paired: two patches a thread
cse.py                drop recomputed rcp.rn / div.rn / sqrt.rn, which ptxas keeps
vectorize.py          merge runs of scalar loads into .v2/.v4 loads where alignment is proven
ptx.py      render    .version/.target, shared declarations, .entry signature, .reg counts, body
```

| module | role |
|---|---|
| `kernel.py` | Load the IR, the buffer table, scalar constants and the launch contract (`arg_order`, grid x block, `smem_bytes`). |
| `lower.py` | Translate statements: launch geometry, memory, barriers, cross-thread combines. |
| `loops.py` | The shape of each loop (unrolled, counted, a branch, prefetching), the accumulators a loop seeds, and the copies that always equal them. |
| `lanes.py` | Find the work the lanes of a warp repeat, have one lane do it and pass it on through shared memory; number the Tile's cells to suit; issue loads in batches. |
| `jam.py` | Rewrite a tiled matmul's IR so that half a block's threads compute two patches each. |
| `options.py` | The optional rewrites by name, for `--disable` and `--enable`. |
| `irtree.py` | Walk the IR tree: every node, the names a subtree uses or defines, a body's statements. |
| `index.py` | Compile integer index expressions, predicates and addresses. |
| `facts.py` | Track a known range and divisor for every index register. |
| `fmath.py` | Emit f32 elementwise ops, from `add.rn` up to `tanh`, `erf`, `log` and `pow`. |
| `dtypes.py` | How each dtype is held, loaded, stored and converted; f64 and integer ops. |
| `tensorcore.py` | Register fragments, `ldmatrix`, `mma.sync`, fragment stores, shared-memory swizzles. |
| `scope.py` | Track IR-name scopes, the cache of computed values, and where values can be hoisted to. |
| `cse.py` | Drop recomputed divisions, reciprocals and square roots after lowering. |
| `vectorize.py` | Merge scalar loads into vector loads after lowering. |
| `ptx.py` | Hand out virtual registers and labels, keep instructions structured, lay out the module. |

Every statement the compiler lowers is written into the PTX as a comment, so the output reads
side by side with the IR:

```
	// for a1 in a1_co..512:128
	mov.f32	%f0, 0f00000000;
	...
$L1_loop:
	// in0 = load x[a0, a1]
	...
	ld.global.nc.f32	%f1, [%rd5];
	// f32 acc0 <- add(acc0, in0)
	add.rn.f32	%f0, %f0, %f1;
```

## Values and names

An IR name maps to one of two things:

* an **integer** (axis coordinate, loop counter, integer `Let`): a `Lin(reg, const)`, the value
  `reg + const`, where `reg` is a `.b32` register or `None` for a compile-time constant;
* a **data** value: its PTX operand, a register (`%f3`) or an immediate (`0f3F800000` for 1.0),
  and its dtype (f32 unless the IR says otherwise; see [Data types](#data-types-dtypespy)).

Registers are virtual and never reused: every result gets a fresh one and ptxas does the real
allocation. That keeps the code generator free of liveness analysis.

Names are **scoped like C blocks** (`scope.py`). Each loop body, branch and butterfly step opens
a scope. A name first defined inside a scope disappears when it closes. Assigning a name that
already exists writes its register in place. That covers accumulators (`acc0 <- add(...)` inside
a loop, read after it) and reduction states (`acc0 = add(acc0, acc0__o)` in a combine program),
the two places the SSA-looking IR really mutates.

## Index expressions (`index.py`)

Index expressions are small trees of `Var`, `Literal`, `BinaryExpr`, `TernaryExpr` and, for a row
an embedding or gather computes from data, `CastExpr`. They compile recursively to `Lin`
values, with constant folding:

* `+` adds the constants and emits `add.s32` only when both sides have registers;
* `*` by a constant distributes over the constant, `(r + c) * k = r*k + c*k`;
* `/`, `//` and `%` fold when both sides are constant. By a constant `k` with the dividend
  known non-negative, they need no divide. A power of two becomes `shr` or `and`. Any other
  `k` becomes a multiply-high by a magic reciprocal (Granlund-Montgomery):
  `a / k = mulhi(a, ceil(2^(31+l) / k)) >> (l - 1)`, with `l = ceil(log2 k)`, exact for
  `0 <= a < 2^31`. This matters because ptxas turns `div.u32 x, 128` into a full
  reciprocal-based division;
* comparisons fold (also when the operands' ranges settle them) or emit `setp`, `&&`/`||`
  short-circuit on constants, `?:` becomes `selp`;
* `(int)v` of a data value converts it as C does (`cvt.u32.u64` for an i64, `cvt.rzi.s32.f32`
  for a bool held as 1.0), into a register of its own that is never reused: the value's
  register can be assigned again.

Keeping the constant part separate lets it reach the **address immediate**. The unrolled
loads `x[a0*4 + 0..3]` share one address register and differ only in the offset:

```
	ld.global.nc.f32	%f1, [%rd9];
	ld.global.nc.f32	%f5, [%rd9+4];
	ld.global.nc.f32	%f8, [%rd9+8];
```

Every pure integer instruction goes through `IndexCompiler.derive`, which memoizes it. A
repeated `a0 * 4` or address computation reuses the earlier register. The cache is scoped with
the names, so a value computed inside a loop or branch is never reused after that body ends,
where its register might not hold the right value. Loads from read-only inputs are cached the
same way. A kernel never writes its inputs, so the four `load mul_c1[0]` of an unrolled body
become one load, through the non-coherent cache (`ld.global.nc`).

`derive` also **hoists**. An instruction whose operands all come from enclosing scopes is
placed at the outermost point those operands allow. That point is a loop's preheader (ahead of
its entry test) or the spot before a branch, both of which come before every later
instruction of the enclosing code. The result is cached there, so loop-invariant address
arithmetic runs once instead of once per trip or per unrolled copy.

**Facts** (`facts.py`). Each derived register records a range and a known divisor. They start
from the launch (`%tid.x < block`, a Tile coordinate `< extent`, a loop counter is
`start + j*step`) and flow through the arithmetic:

```
a0_co in [0, 127]   ->   a0_co * 4 in [0, 508], a multiple of 4
```

The lowering uses them in three places: to count loop trips, to fold comparisons, and to prove
addresses aligned for vector loads. Every rule is exact or gives up.

Multi-dimensional indices flatten row-major against the buffer's shape from the graph:
`x[a0, a1]` into `(64, 512)` is `a0*512 + a1`.

## Launch geometry: `Tile`

A `Tile` maps one thread to one cell of its iteration space. The global thread id is
`ctaid.x * ntid.x + tid.x`, decoded row-major with the last axis fastest. The first axis needs
no modulo. When the tile rasterizes a 2-D block grid (`raster_group`), the block pair is decoded
with the same grouped swizzle Emmy schedules, so CTAs stay where the IR expects them.

The bounds guard is not in the IR. When the launch carries more threads than the tile has
cells (`p00`: 64 cells, 256 threads), the extra threads branch to the exit. `lane`
(`tid & 31`) and `warp` (`tid >> 5`) are defined only if the body uses them.

Row-major is the default, not a rule: where the body lets any thread run any cell, the cells
are numbered in the axis order that gives lanes the most work to share
([Lanes that share work](#lanes-that-share-work-lanespy)).

## Loops and accumulators

A loop's shape comes from its **trip count**. A `StridedLoop`'s start is usually a thread
coordinate whose range is known, and that often makes every thread's count known.
`r01`'s `for a0 in a0_co..1024:128`, for example, runs exactly 8 trips on every thread.

* **The same small count on every thread:** the body is emitted once per trip with no loop at
  all. Each copy binds the loop variable to `start + k*step`, so index math folds into
  address immediates and all the copies' loads can be in flight together.
* **The same large count:** a real loop that runs 8, 4 or 2 trips per iteration, with the
  factor dividing the count, so no remainder loop is needed (`r02`: 512 trips, 8 per iteration).
* **At most one trip:** a branch (`m02`'s `for _fa in tid..32:256`).
* **Otherwise:** 4 trips per iteration while they fit, then single trips.

A loop with a constant start gives ptxas a constant trip count. Measurements showed that inside
another loop ptxas does best on its own: it unrolls the loop and hoists its invariant loads
out of the outer one. So those loops stay rolled, unless they read shared memory, because
ptxas never merges shared loads across trips. A long loop that is not inside another loop is
unrolled here, as NVVM does for the reference, because ptxas may leave it rolled.

Attention kernels walk the keys in an outer loop around one inner product per query row, and
three more rules come from measuring them in both layouts the IR uses:

* **Inner loops that stream rows are unrolled here.** In SDPA, `k[..., key, d]` is read along
  `d` and changes with every key. ptxas cannot hoist those loads out of the key loop and keeps
  them scalar; unrolled here, `vectorize.py` turns them into `.v4` loads, a quarter of the
  instructions (`w_a_sdpa`: 53.9 -> 39.6 us; a 256-key SDPA: 472 -> 124 us).
* **A short key walk is unrolled whole.** With `q @ kt`, each key's column of `kt` is scattered
  and loads one float at a time. When the walk has at most 64 keys and fits in 16384 IR
  statements, the whole loop is unrolled, so ptxas can issue one key's loads while the
  previous key's softmax update still runs, as NVVM does (`v_a_32x64`: 25.3 -> 13.0 us). An
  SDPA walk stays rolled: its trips already load in vectors, and unrolled it ran up to 1.9x
  slower.
* **A walk that stays rolled prefetches.** A trip cannot start its dot products until its
  key's row of k (or column of kt) and of v arrive. So each trip first issues the next key's
  loads into a second set of registers, then computes with the values the trip before
  loaded, and finally moves the new ones over (the next key is clamped to the last, so the
  final trip's loads stay in bounds). The loads arrive while the previous key's dot products
  and softmax update run. ptxas cannot undo this the way it re-sinks loads moved up inside
  a trip: the values cross the loop's back edge. It applies to a top-level loop with
  constant bounds whose inner loops are all unrolled here, so that every load site reads one
  fixed address per trip. Such a loop unrolls its inner loops whatever their size: with the
  loads a trip ahead, the stalls that made ptxas's own schedule of them better are gone. Over
  the 24 attention kernels this changes, time fell to 0.36x to 0.97x (`a01`: 76.4 -> 43.7 us
  against the reference's 74.4; `y_s_1x2x48x64`: 43.7 -> 19.1 us against 25.2).

**A module must fit the runner**, which takes at most 2,000,000 characters of PTX. Unrolled
whole, an f64 attention that emmy schedules as three passes over 32 keys of 64-element dot
products (`c_f64_y_a_64x64x32x64`, with each f64 `exp` taken in f32) came to 2.3 million. So
`compile_file` compiles a module again with the unrolling budgets halved, then quartered,
then off (only the loops the IR marks, or that index fragments), until it fits: 2.3 million
characters at the full budgets, 105,000 at half.

Real loops are bottom-tested: one entry test (folded away when the bounds prove it), then
one compare and branch per iteration. The trips always run in order, so every accumulator
folds exactly as the IR says.

A loop with `seed` first sets each accumulator it folds to the fold's **identity**, taken from
the op itself: 0 for add, 1 for multiply, and `-1e30` for maximum. Emmy uses `-1e30` rather than
`-inf`, which matters for online softmax: `exp(-1e30 - m)` is 0, while `-inf - (-inf)` would be
NaN. Accumulators of nested loops are seeded by those loops, at each outer trip.
`Accum(base=...)` folds into `base` rather than the accumulator itself: `acc = base + value`.

**Accumulators that always hold equal values are computed once.** Emmy repeats online
softmax's running max and sum for every output column a thread owns: `acc1__c0_0` and
`acc1__c0_1` are both row 0's max, updated by the same `max` of the same score on every key,
so `a01` computes 16 exps per key where 8 give the same answer. Neither ptxas nor NVVM merges
values that are carried around a loop. Before a seeding loop is emitted, its accumulators are
grouped by identity. The values of one trip are then numbered (`_value_numbers`), on the
assumption that the members of a group are equal when the trip starts, and a group whose
members come out with different values is split. When no group splits, the assumption holds
on every trip, by induction. The first member of a group is the only one computed. It gets
each trip's new value in a fresh register, because the others still read the old value until
their own update; their names then stand for its new value, and it moves back into the loop's
register at the end of the trip. The copies' identical score and exp arithmetic is left to
ptxas, which merges it within the trip. Results are the same bits, from half the exps. Over
the 19 attention kernels it changes, time is 0.91x (`v_a_rect`: 58.0 -> 33.4 us,
`y_s_1x1x256x64`: 111.3 -> 78.5 us, `a01`: 45.5 -> 41.6 us), with one exception:
`y_s_2x2x64x32`, which reloads 8 query rows from L1 on every key, went 45.8 -> 64.2 us
(the reference: 78.5 us).

A `multiply` whose only use is the very next `acc <- add(base, p)` (base is the accumulator
itself when the IR names none) becomes one `fma.rn.f32`. That is what nvcc makes of the
reference's `acc += a * b`, and of online softmax's `acc * alpha + v * beta`; the second
shortens the chain that carries each key's update to the next (`v_a_rect`: 62.1 -> 41.6 us;
over the 38 kernels it changes, 0.975x the time, though `a01` went 43.7 -> 45.8 us as
ptxas scheduled the shorter code differently). An f64 value held in f32 counts as f32 here,
as Emmy's CUDA multiplies its `float` locals: the f64 dot products had been separate `FMUL`
and `FADD`, against the reference's `FFMA` (0.99x the time over the 37 f64 kernels it changes).
A product by 1.0 (softmax's `one * beta`) is an exact add. Pointwise code keeps separately
rounded `mul.rn` and `add.rn`, as numpy rounds them.

## Memory

| IR | PTX |
|---|---|
| `Load` of an input | `ld.global.nc.f32`, or `.v2`/`.v4` when the IR groups 2 or 4 names |
| `Load` of a scalar constant | no load: the immediate, as for a `Let` (below) |
| `Load` of an output or shared array | `ld.global.f32` / `ld.shared.f32` |
| `Write` | `st.global` / `st.shared`, `.v2`/`.v4` for a grouped write |
| `Write (atomic)` | one `red.global.add.f32` per value |
| `Smem` up to 48 KiB in total | one `.shared .align A .b8 sh_name[bytes]` per array |
| `Smem` beyond 48 KiB | `.extern .shared` pool, arrays packed in declaration order (meta.json's `smem_bytes`) |
| `CpAsyncCopy` | `cp.async.cg.shared.global` (16 B) or `cp.async.ca` (4/8 B), plus the lane's stripe offset |
| `CpAsyncCommit` / `CpAsyncWait` | `cp.async.commit_group` / `cp.async.wait_group N` |

Global addresses are `base + mul.wide.s32(index, 4)`. Shared addresses are 32-bit:
`mad.lo.s32 index, 4, sh_array`.

Scalars of the torch expression (an epsilon, a scale, `mean`'s count, the 1.5 of `x ** 1.5`)
reach the kernel as one-element buffers that the graph fills from a `ConstantOp`. The launch
still passes them, but their value is in the IR, so a `Load` of one becomes the immediate
(`0f3FC00000`) instead of a memory read. Values can then fold: `reciprocal` of a count is
done by ptxas, and `pow` picks its method from the exponent (under f32 math). A value that
meta.json gives differently from the IR is left to be read at run time.

After lowering, `vectorize.py` merges runs of scalar loads through one base register at
consecutive offsets into `.v2`/`.v4` loads. m01's unrolled inner product reads one column of
A per trip; four trips become one `ld.shared.v4.f32`. The base register's divisor from the
facts, together with the offset, must prove the address aligned to the vector's size. Moving a
later load up is safe because nothing in between may write that memory (a store, a
`cp.async`, a barrier, a branch or a label ends the region) or touch its destination register.
m01 goes from 256 scalar shared loads to 96 vector ones, the same count as NVVM's code for the
reference.

Before that, `cse.py` removes recomputations. Emmy repeats pure scalar work per output tile:
f16 attention takes each row's `reciprocal` of the softmax sum once per 16x8 tile it stores, 8
times per row. ptxas merges repeated arithmetic itself, but not `rcp.rn`, `div.rn` or
`sqrt.rn`, whose slow path it calls as a subroutine: each copy stays, with its `CALL`. The pass
makes a repeat of those read the first result instead, when both are unguarded and in one
basic block, no instruction between them writes a source or reads the repeat's result, and no
other instruction writes either result register. In `t_s_f16_1x2x64x64` that removes 56 of 64
reciprocals and their calls: 15.0 -> 13.0 us, the reference's time. The same conditions let it
drop an f64 round trip of an f32 value: emmy's f64 kernels take `exp` in f32, widen it to the f64
the IR names, and narrow it again for an f32 accumulator, two conversions ptxas keeps. On the 17 other kernels it
changes, time is unchanged (0.999x). Merging the cheap ops as well gave ptxas's SASS back
almost unchanged, and moved `x_a_16` from 4.8 to 6.8 us, so those are left to ptxas.

## Cross-thread combines

**`WarpShuffle`** is an XOR butterfly over `length` lanes. At distance 16, 8, 4, 2, 1 each lane
fetches its partner's states (`shfl.sync.bfly.b32` under `activemask`) and runs the IR's
combine program on them. The combine is ordinary `Assign`s, so a plain sum and online
softmax's coupled (max, sum) pair go through the same code: the IR says how to combine and
the compiler only routes the values.

**`TreeHalve`** folds one partial per warp through shared memory. At stride
`s = length/2, ..., 1`, entry `i < s` combines entry `i + s` into itself, followed by a
barrier. Every thread then reads entry 0. The combine program is the same as the shuffle's.

`Sync` is `bar.sync id` (or `bar.sync id, count`, or `bar.warp.sync`). `Cond` is `setp` plus a
branch around the body, and around the `else` when there is one. `Select` (a value chosen by a
coordinate predicate: causal masks, the tail of a split reduction) is a chain of `selp`, one per
branch whose predicate the facts leave open; a settled one costs nothing.

A `Select` whose candidates are all loads of one input, made for it alone, selects the index
instead and loads once (`_select_load`, added after the hackathon). The IR loads every
candidate first, and one that is not chosen may lie outside its buffer: `roll(x, 7)` reads
`x[i - 7]` and `x[i + n - 7]`, one of them out of range for every `i`. Emmy's CUDA reads
both. The simulator's bounds check found it; a GPU returns whatever is next to the buffer
and the result is right, until the buffer ends at the edge of a mapping.

## Lanes that share work (`lanes.py`)

Added after the hackathon. Emmy's attention Tile gives a thread a few output columns of a few
query rows, and under `for key` every thread computes those rows' scores `q[row] . k[key]`.
The threads that hold one row are neighbours in a warp, so a warp computes each score 16 or
32 times. One lane can compute it and pass it on. Blocking the keys this way is the first
winner's idea, and so are three of the steps below: the softmax by block, the lanes that
share a key, and the rows given lanes of their own (see
[Head to head with the winners](#head-to-head-with-the-winners)). Two of them regroup sums
(`block`, `split`); with those two switched off no result bit changes.

**What lanes share.** Thread `l` of a block holds cell `ctaid * block + l`, so an axis whose
stride in the cell numbering is a multiple of G has one coordinate on each aligned group of G
lanes. `lane_groups` follows that through the body: a value computed from shared values is
shared, and a load is when its index is and the kernel never writes the buffer. A top-level
loop's body then splits into a *shared* part (pure, shared by a group of at least 4 lanes,
reading nothing the loop carries from trip to trip, and at least 16 statements a trip) and
the rest.

**Blocks of G trips.** In place of G trips that each compute everything:

```
for key:                                    in blocks of G keys:
    s = q[row] . k[key]      (every lane)       lane r: s = q[row] . k[key0 + r]; store s
    softmax update with s                       bar.warp.sync
    out[col] += w * v[key, col]                 for each key of the block:
                                                    s = lane (key - key0)'s; the same update
```

Each lane has a slot in static shared memory (`sh_lanes`) for what the rest reads of the
shared part. The slots are as wide as the widest loop needs, found by lowering the kernel
once, and a kernel is left alone when it uses shared memory itself, when a slot would pass
64 values, or when the slots would pass 48 KiB. Every value is computed by the instructions
it had before and folded in the same order, so results are the same bit for bit; a lane
just computes a sixteenth or a thirty-second of the dot products.

**The replay.** What is left per key is online softmax: a running max `m`, and two
exponentials of it, `exp(m - max(m, s))` and `exp(s - max(m, s))`. `m` is folded from shared
scores only, so every lane's `m` is the same, and the two exps are too, but they depend on
the trips before and cannot go into the shared part. A fold like that is cheap to run twice.
Once a block's scores are in their slots, every lane folds them in order, and lane `r` keeps
`m` as it was before trip `r`. With it lane `r` computes its own trip's two exps and stores
them in a second part of its slot. What every lane still does per key is a multiply and an
fma per output value (`_scan_split`). A `multiply` and the `add` that takes it are one fma
before and after: the split never parts them, or rounding would change.

`a01_attention` in the simulator: 43786 instructions a thread become 4557, with the same
output bits.

**Softmax by block** (`block`, `_merge_plan`). The replay keeps the IR's arithmetic: every
key rescales every sum. Online softmax does not need that. A trip with score `s` and value
`x` does

```
g = max(m, s);  alpha = exp(m - g);  beta = exp(s - g);  A = A * alpha + x * beta;  m = g
```

so `A * exp(m)` is the plain sum of `x * exp(s)`, and over a block of trips, with `M` the max
of `m` and the block's scores,

```
A = A * exp(m - M) + sum of x_j * exp(s_j - M);  m = M
```

The lanes hold the block's scores one each, in registers, so `M` is a butterfly of shuffles
away (5 for 32 lanes) and no score goes through shared memory. Lane `j` then weighs its own
key, `beta_j = exp(s_j - M)`, and stores that; every sum is rescaled once a block; and a key
costs one fma a sum where it cost two multiplies and an fma. The normaliser goes further:
its `x` is the constant 1, so it is the same on every lane and no lane needs it before the
loop ends. Each lane keeps a part of it, to which it adds its own key's weight alone, and
the parts are added up after the loop by one more butterfly. A lane with no key in a short
last block takes the score -inf, a weight of 0.

The weights are stored side by side (`tight`): a key's weights go in the slot of the key's
number in the group, and a slot is no wider than the weights are. With one query row a
thread that is 4 bytes a lane, so one vector load reads four keys' weights where four scalar
loads read them before. The first race against winner 1 had a dozen attention kernels 3% to
11% behind with the same instruction counts in PTX; in the machine code winner 1 had 32
`LDS.128` where ptxc had 128 `LDS`. That was all of it (`y_a_128x64x128x64` 5.4 -> 4.8 us;
25 kernels).

The scan is matched statement by statement (the max, the two differences, the two exps, and
`A * alpha + x * beta` for every sum), and anything else in it leaves the replay in place.
The result is the same sum rounded elsewhere, so this is the first rewrite here that changes
output bits; `--disable block` gives the replay back. All 28 shared softmax kernels of the
test problems take it.

**Lanes that share a key** (`split`, `_split`). A lane reads the key of its trip. Keys stored
column by column (`kt[d, key]`) put the lanes' elements side by side, and a load across the
warp reads two cache lines. Keys stored row by row (`k[key, d]`, what
`scaled_dot_product_attention` gives) put them a row apart, a line for every lane, and the
load takes that much longer. There S lanes share a key: each reads 64 bytes of its row, one
line between them, and sums that part of the dot product, and a butterfly over the S lanes
adds the parts. A block is then G / S keys. S is the row's bytes over 64, kept to at least 4
keys a block, and not used past 8 values a key (with 14 query rows a thread, twice the
blocks cost more than the loads saved). It regroups the dot product, so it goes with the
softmax by block.

**Loads in batches.** (For a kernel without `.minnctapersm 1`; with it, see *One wave of
blocks* below. In the test problems every shared f32 kernel now has it, so the gates are
reached with `--disable hint` or a launch of more than 128 blocks.) With the arithmetic gone,
a shared loop is a row of loads, and how ptxas schedules them decides its time. What we
measured on sm_89, reading SASS:

* ptxas orders the instructions of a basic block itself, whatever order the PTX has, and
  tends to put a load right before its first use. The warp then waits about 30 ns for each
  "load, then use" in turn, where loads issued together would overlap.
* ptxas moves a load down past a conditional branch when only one side uses the value, so a
  never-taken branch alone does not keep loads ahead of it.
* It hoists a loop's unchanging `ld.global.nc` loads (the query row) out of the loop when it
  has registers, and they then hold registers through the whole loop. `ld.volatile` stops
  that, and is slower on the GPU (`y_s_1x4x128x64` 11.8 -> 42 us), so it is not used.
* `bar.warp.sync` assembles to nothing.

So the shared stages issue loads a batch ahead, behind a *gate*: a conditional branch that is
never taken. It tests the low word of a buffer's address, which is even, against an odd
constant, a different one at each gate, or ptxas folds the gates into one. The branch goes
to a *cold block* after the kernel's `ret`, which adds up one register of every load since
the last label or branch and stores the sum. The loaded values are now needed on both sides
of the gate, so the loads stay ahead of it and are issued together:

```
loads of units 0 .. n-1 | unit 0, loads of unit n | unit 1, loads of unit n+1 | ...     ( | a gate)
```

`n` is what fits in registers: 136, less the loop's accumulators and the values the replay
holds, over the values a unit loads (`Plan.held`). Near the 255 registers a thread has,
ptxas spills, and by hundreds of registers on a small change, so the budget is set where
the 25 shared f32 attention kernels assemble without spilling. Only loads of f32 inputs are
batched: f64 kernels are bound by their arithmetic, and spilled. A gate with no load to hold
is dropped (`_cold_blocks`).

**One wave of blocks** (`hint`, `unroll`). The gates were a way round ptxas holding registers
back. `.minnctapersm 1` removes the cause: told that one block a multiprocessor is enough,
ptxas uses every register a thread can have and issues loads early itself. For a shared
kernel of f32 data launched as at most 128 blocks (fewer than the multiprocessors of the
GPUs measured) ptxc now gives the hint and leaves the gates out. Over 17 attention kernels
that was 0.92x the time of the gates; the gates left out without the hint, 1.39x.

With every register at hand the blocks of a shared loop are also emitted one after the
other, not as a loop (up to 64 of them, while the module stays under about 1 MB; what every
block loads alike, the query's row, is then loaded by the first: `keep`). ptxas then starts
a block's loads during the block before: the faster on 12 of the 13 kernels with more than one block, 0.85x the time on
those. The thirteenth took twice as long. `a01` holds four query rows of 64 values throughout, more than a thread has
registers; in a loop each block reloads them, and unrolled ptxas tried to keep them and
spilled. So a loop is unrolled only when what it reads alike on every trip, and its
accumulators, leave 32 registers over (`_blocks_unrolled`). Kernels with data other than
f32 keep the loop and get no hint: unrolled, f64 kernels took from 0.45x to 1.47x the time.

**Which cell a thread runs.** While a Tile's cells do not meet (plain statements, no `lane`
or `warp`), which thread runs which cell is free. Emmy numbers attention's cells (row block,
column block, row, column), and a row's 32 columns lie in two blocks: groups of 16. The
compiler tries every order of the axes, up to 5 axes, and takes the one with the largest
group for the loops there are to share; numbered (row block, row, column block, column) a
row fills a warp (`_placement`). A rasterized Tile is numbered row by row for the same reason.

**Rows with lanes of their own** (`pad`). When a thread holds 3 output columns, a row of 64
columns has 22 cells, and no aligned group of lanes holds one row, whatever the order. But
Emmy's launch often has threads to spare: `y_a_16x64x512x64` has 352 cells in two blocks of
256 threads. Each row is then given 32 lanes. The 10 lanes left over take the place of the
row's last cell without being it: they compute a key's score like any lane, take part in the
butterflies, and their stores are switched off by a predicate (`visit_Write`). That kernel
went from 222 to 23 us. Where the launch has no room for that, a row goes in two parts:
`v_a_32x64` has 32 rows of 22 cells in 768 threads, so 16 cells of each row go on a group of
16 lanes and the other 6 on a group of 8, whole warps of each. The Tile's body is lowered
once for each part, with that part's groups, and a thread branches to the one its number
falls in. The parts take turns through the launch (`mix`): four rows' first parts, two
warps, then the same rows' second parts, one warp. A lane of the smaller part has more work,
and with all of that part in one block that block was the kernel's time: 5.6 us, and 4.5
with the parts mixed, since a multiprocessor's time is the instructions of all its warps.
For the same reason a part of 4 lanes pays only when mixed: `x_a_cross`, rows of 11 cells
as 8 + 3, took 27.5 us not shared, 26.5 in parts one after the other, 21.5 mixed, and 20.1
with its 32 blocks unrolled as well.

Each step has a switch, for measuring it (`python compile.py --disable share`, `scan`,
`block`, `split`, `tight`, `batch`, `unroll`, `keep`, `place`, `pad`, `mix`;
`ptxc/options.py`), and so do the rewrites outside lane sharing (below, and `hint` and
`guard`). `--disable block+split+deal+chains+spread` is the compiler that regroups no sum
and changes no output bit. If lowering fails with any of them on, the kernel is lowered
again with all of them off, and a line on stderr says so.

**What it does not reach.** Four of the 32 f32 attention problems share nothing: they split
the keys across threads and combine with a `WarpShuffle`, so the lanes of a warp hold
different keys of one output and have no work alike. Kernels that use shared memory
themselves (the tensor-core ones) are left alone.

## Rewrites outside attention

After the first race against the winners, the kernels where the first winner was still ahead
were mostly not attention. Each of these has a switch, and each was kept only after a race
of all 358 problems showed no problem slower ([Head to head](#head-to-head-with-the-winners)).

**A long sum dealt in vectors** (`deal`, `chains`; `loops._deal`). T cooperating threads sum
a long input as `for i in c..N:T: acc += x[i]`, thread c taking every T-th element, and
combine their partials afterwards. Which thread folds which element is free while each is
folded once. So thread c takes elements 4c .. 4c+3 of every 4T: four neighbours, one vector
load, a quarter of the loads; and each of the four folds into a partial of its own, four
short chains of adds where there was one long one. It applies when the loop starts at a Tile
axis that counts the T threads, has at least 64 trips, only loads, computes and folds by
add, max or min, and every accumulator goes next into a `WarpShuffle` and a `TreeHalve` of
the same fold with nothing else reading it. `r02_big_sum` 6.5 -> 5.3 us. The sum is
regrouped.

**A small tree folded in registers** (`tree`; `lower._tree_in_registers`). A `TreeHalve`
over 4 partials is two levels in shared memory, each with a store and a barrier. Instead
every thread reads the 4 partials and folds them itself, pairing them as the tree does: one
barrier where there were three, and the same bits. Only for at most 12 values (partials
times states): every thread now reads them all, and with 3 states of 16 partials that was
6% slower than the tree. 124 kernels have such a tree; those with thousands of small blocks
gain (`w_f_swiglu` 5.8 -> 5.1 us).

**One exp of two** (`oneexp`; `lower._exp_pair`). Online softmax's step, and the merge of two
of its states, take `exp(m - g)` and `exp(s - g)` with `g = max(m, s)`. `g` is one of the
two, so one difference is `x - x` and its exp is 1. One exp is taken, of the difference that
is not `x - x`, and the other result is `1 + (x - x)`, which is 1, or NaN where x is not
finite, as the exp would have been. The bits are the same (the simulator checks), and a
softmax kernel has about half the `ex2` it had (19 kernels; `v_a_256x16` 9.0 -> 8.3 us).

**Idle threads join the cells** (`spread`; `loops._spread_lanes`). `w_m_skinny` has 64 cells
in a block of 256 threads, and its two warps each walk 2048 products while six warps' worth
of threads have left. A multiprocessor issues instructions faster to eight warps than to
two. So each cell gets 4 lanes, which take the trips in turn (lane p the trips p, p + 4,
...), a butterfly adds their sums, and one of them stores. In turn, not a quarter of the
range each: side by side the lanes read neighbours, and with a quarter each every lane read
a cache line of its own, 1.5x the time the kernel had before. 14.8 -> 11.2 us. The sums are
regrouped.

**Two patches a thread** (`jam`; `jam.py`). Emmy's tiled matmul has every thread of a block
compute a 2 x 2 patch and all of them copy the tiles into shared memory. With every warp
computing, the kernel's time is the instructions it runs. The rewrite is IR to IR, before
lowering: the first half of the block's threads compute two patches each, neighbours along
the output's columns, and the other half only fill the tiles. What both patches read (the
rows of A) is loaded once, and what differs (the columns of B) is four neighbours, a vector.
Whole warps of each: a first version paired neighbouring threads, so that every warp was
half idle, and since a warp runs every instruction that any lane of it does, `m01` went
from 15.9 to 20.2 us. With whole warps: `h_m1_matmul_256` 5.4 -> 4.8 us, `m01_matmul_512`
15.9 -> 15.1. Every sum keeps its order.

## f32 math (`fmath.py`)

Correctness means matching numpy within the problem's tolerance, and the pointwise problems use
`rtol = atol = 0`. So arithmetic uses explicit IEEE rounding: `add.rn`, `mul.rn`, `div.rn`,
`rcp.rn`, `sqrt.rn`. Without the `.rn`, ptxas may contract `a*b + c` into one fma and round
once where numpy rounds twice. `rsqrt` is `rcp.rn(sqrt.rn(x))`, which is exactly what numpy
computes.

PTX has only approximate 2^x and log2 (`ex2.approx`, `lg2.approx`), so the transcendental ops
are built from them, from polynomials, or both:

The last column is the largest relative error measured on the GPU against float64, over a
sweep of each op's input range.

| op | method | max relative error |
|---|---|---|
| `exp` | x clamped to [-104, 89] (NaN passes), `x*log2(e)` split into hi + lo (fma recovers the rounding error), `ex2.approx.ftz(hi) * (1 + lo*ln2)` | < 4e-7 over [-87, 88] |
| `tanh` | `x + x^3 P(x^2)` below 0.55 (polynomial fitted for relative error), `1 - 2/(e^2|x| + 1)` above | < 4e-7 |
| `erf` | `x P(x^2)` below 1, `1 - exp(-x^2) R(|x|)` on [1, 4], then +-1 | < 4e-7 |
| `log` | fdlibm's reduction to [sqrt(2)/2, sqrt(2)) and its coefficients | < 4e-7 |
| `pow` | repeated squaring for integral \|y\| <= 64, `x^k sqrt(x)` for y = k + 1/2, else `exp(y log|x|)`; C `powf`'s sign/NaN/zero/inf rules | < 2.6e-7 for integral \|y\| <= 7 and half-integral \|y\| <= 2.5; 2.6e-6 at y = 64; through exp and log (fractional y, integers past 64) 1.4e-6 to 8.8e-6, growing with y log x; x over [6e-6, 1.6e5] |
| `sigmoid`, `silu` | compositions of the above in numpy's operation order | < 4e-7 |
| `gelu`, `gelu_tanh` | the same; the formula's `1 + erf` cancels in the far negative tail | abs. error < 5e-7 |
| `sin`, `cos` | cephes' `sinf`: reduce by the nearest even multiple of pi/4 (pi/4 in three f32 parts, one fma each), then a polynomial for sin or cos picked by the multiple, which also sets the sign | < 2.4e-7 up to \|x\| = 1e4 |
| comparisons, `where`, `&&`/`\|\|` | 1.0/0.0 masks: `set.<cmp>.f32.f32`, `selp` | exact |

For scale, one f32 ulp is 6e-8 to 1.2e-7 of the value, so 4e-7 is 3 to 7 ulp.

`pow`'s exponent is nearly always a constant of the graph (`x ** 3`, `x ** 1.5`). Then only
the method for that exponent is emitted, with its fix-ups for negative x, zeros and infinities.
`x ** 3` is two multiplies, and `x ** 1.5` is `x * sqrt(x)`, within 1 ulp where
`exp(1.5 log x)` was off by up to 24. About 8 PTX instructions per element replace 100: a
run-time exponent computes every method and selects one. On 2^18 elements `x ** 3` and
`x ** 2.2` take 3.0 us against the reference's 4.8 us.

These are all the f32 ops Emmy's own CUDA renderer accepts (`op_to_expr`), so every
elementwise op a traced problem can contain is covered.

The polynomial coefficients for `tanh` and `erf` were fitted by weighted least squares toward
minimax relative error. Each was checked in float32 Horner arithmetic before use, and then on
the GPU over its whole input range against float64.

## Data types (`dtypes.py`)

| dtype | in memory | held in | arithmetic |
|---|---|---|---|
| f32 | 4 bytes | an f32 register | `fmath.py` |
| f16, bf16 | 2 bytes (`ld/st .b16`) | an f32 register, at 16-bit precision | `fmath.py` in f32, then one rounding to the dtype |
| bool | 1 byte (`ld/st .u8`) | an f32 register, 1.0 or 0.0 | the comparison and logic ops |
| f64 | 8 bytes | an f32 register (the default, as Emmy's CUDA holds it), or an f64 register with `--exact-f64` | f32; with `--exact-f64`, `add/sub/mul/div.rn.f64`, `sqrt.rn.f64`, min/max, comparisons, and other functions through f32 |
| i32, i64 | 4, 8 bytes | a `.b32` / `.b64` register | integer instructions |

Every statement converts its operands to its own dtype first, as C converts `acc += x`: an
`Assign` to its dtype, an `Accum` to the accumulator's, a `Write` to the buffer's, and a
comparison to the type its operands meet in (any float makes it a float). Emmy's IR is mixed:
an f16 softmax keeps its running max in f16 and its sum in f32, and an int32 sum accumulates in
f32 and writes i64.

A 16-bit float always holds a value its dtype can represent, so reading it as f32 costs nothing,
and an op on it is an f32 op plus one rounding (`cvt.rn.f16.f32` then back; for bf16,
`cvt.rn.bf16x2.f32` and a mask, since `cvt.f32.bf16` needs sm_90). For add, subtract and
multiply that is exactly the correctly rounded 16-bit result, which is what torch computes:
the f32 product of two 16-bit values is exact, and so is the f32 sum unless the exponents are
too far apart for the smaller operand to matter. Emmy's own CUDA differs here (bf16 locals are
`float`, f16 ones `__half`), and our results are closer to numpy's (`d_p_f16_fma`: 0 against
the reference's 7.8e-3 error). Stores round once, in their own conversion.

By default an f64 value is held in an f32 register, as Emmy's own CUDA holds it: it declares
every f64 local `float`, even in a plain f64 multiply. Loads round to f32 as `cvt.rn.f32.f64`
does (below), the arithmetic is f32, and stores convert back. sm_89 is Ada, every part of which
(and the RTX 5090 runner) runs f64 at 1/64 of the f32 rate, and Emmy's IR keeps the sums and
maxima of its f64 kernels in f32 anyway, so f64 arithmetic buys these kernels no accuracy: on
the 32 f64 attention problems it took 1.71x the reference's time for the same median error
(4.2e-7), against 0.60x in f32. `--exact-f64` (or `PTXC_EXACT_F64=1`) computes in f64 what
the IR declares f64, for a GPU with fast f64 (A100 and H100 run it at half the f32 rate) or a
kernel that needs it; f64 transcendental functions are evaluated in f32 in either mode.

That leaves the reads as the f64 kernels' bottleneck. Ada and the RTX 5090 run
`cvt.rn.f32.f64` on the f64 unit too, at the same 1/64 rate, and a kernel converts an element
each time it loads it (attention once per query row for every key), as often as the reference
does. So in loops three reads in five are rounded to f32 in integer instructions instead
(`_read_f64`), to the same bits: the top 24 bits of the significand, rounded to nearest even by
the 29 below, under the rebiased exponent; inf from 2^128 up, NaN kept; and below 2^-126 one f32
multiply rounds x * 2^126, held as a normal f32 with the dropped bits as a sticky last bit, to
f32's subnormals. That is about 20 ALU instructions, about what one `cvt` costs the f64 unit,
so the two run side by side: the f64 unit converts the other two reads in five, the share that
balanced them in the kernels measured. Every read in integer instructions made
`c_f64_x_a_48x80x40` (a single block) slower than `cvt` alone, 980 against 909 us, and made
long modules longer than the runner takes, which then unrolled less; one read in two slowed
`c_f64_a01_attention` (969 against 618 us), whose q and k reads alternate, and one in three left
`c_f64_x_a_48x80x40` at `cvt`'s time. The split goes by emission order, so which read lands on
which unit shifts with the code around it: `c_f64_a02_attention_128` took 525 or 621 us in two
versions whose loops differ in nothing else. Outside loops reads stay `cvt`: straight-line code
holds what it loads at once, and there the integer form cost registers
(`c_f64_y_a_64x32x16x32`: 48 -> 168 registers and 5 KB of spills, 1.50x the time). A module the
integer form would take past the runner's limit is compiled with `cvt` alone before it unrolls
less (8 of the f64 kernels).

The integer form also made ptxas stop hoisting loads out of loops: the key walk of
`c_f64_a01_attention` reloaded and reconverted the query row for every key, 128 loads a trip
instead of 64, and took 1.25x the time of `cvt` alone. So a prefetching loop (under Loops) now
loads an f64 read whose address does not change with the key once, before the loop, for all its
trips (up to 64 values): a01 then took 0.84x, `c_f64_w_a_512x64` 0.58x instead of 1.18x. Over
the 46 f64 kernels the reads change, the time is 0.84x that of `cvt` alone (`c_f64_m01_matmul_512`:
321 -> 136 us, `c_f64_x_a_48x80x40`: 909 -> 601 us); the one slower, by 5%, is
`c_f64_x_r_big_unpinned`, a single block summing a million values, each read once.

The offline tests run the emitted instructions over 600,000 values in numpy against numpy's own
conversion; on the GPU the integer form gave `cvt.rn.f32.f64`'s bits for 16,384 values, 7,500 of
them below f32's normal range (the runner's JSON carries no inf or NaN inputs).

Integer `//` and `%` round toward minus infinity, as torch does; PTX's
`div` and `rem` truncate, so a sign fix follows (by a power of two, `//` is `shr.s32` and `%` an
`and`). Emmy's CUDA uses C's truncating `/` and `%`, and fails `d_p_i32_floordiv` and
`d_p_i32_mod`; it also fails to compile the f16 layer norm.

Cross-thread combines move a state in its own dtype. Emmy's IR is mixed here too: an f64
softmax folds its running max in f64 while its `WarpShuffle` and `TreeHalve` say f32 and its
shared array is `float` (its CUDA reads the f64 input into a `float`). With `--exact-f64` the
max stays f64 in registers; `shfl.sync` moves 32 bits, so an f64 or i64 state crosses lanes in two halves
(`mov.b64 {lo, hi}`, two shuffles, `mov.b64` back), and the tree reads and writes the shared
array in the array's dtype, converting to the state's. A write to a register of another class
than the statement's dtype stops the compiler with a message.

The runner allocates f16, f32, f64, i32 and i64 buffers, not bf16 or bool. `tools/run_packed.py`
runs those problems anyway, passing each such buffer as int32 words holding the same bytes.

The 15 open problems were also generated with every input in f16, bf16, f64 and i32
(`tests/expressions_cross.py`, problems `c_*`; i32 where torch has an integer form). That found
three kernels that produced PTX ptxas rejects, all fixed: the two shuffle cases above, and the
key prefetch of attention (under Loops), which loaded f32 whatever the buffer's dtype. Emmy
cannot schedule bf16 attention, and it accumulates f64 matmuls in f32, as its CUDA does, so
those two are checked at f32 accuracy.

The 49 attention and reduction problems of `tests/expressions_variants.py` were then
generated in f16 and f64 too (98 more `c_*`). They found four more gaps, all fixed:

* An f64 running max that emmy merges with an f32 `Accum` (an f64 attention's split rows):
  the fold wrote f32 into the f64 register. An `Accum` whose accumulator is held in another
  dtype now folds in the statement's dtype and stores the result back converted.
* f64 attention unrolled past the runner's limit on a module (under Loops).
* f16 attention with split K on tensor cores stores its partial products with an atomic
  `RegStore`, which was not implemented (under Tensor cores).
* `tools/generate.py` listed those split-K kernels in the cuda stage's order, the kernel that
  reads the partial sums first; it now orders the kernels producers first.

The f64 gaps are in what is now the `--exact-f64` mode; the offline tests assemble every f64
kernel in both modes. An f64 max goes through emmy's `float` shared array in the tree combine, so its result is
rounded to f32 (the reference's too, which keeps it all in `float`); those three are checked at
f32 accuracy.

## Tensor cores (`tensorcore.py`)

emmy schedules f16 and bf16 matmuls on `mma.sync.aligned.m16n8k16.row.col.f32`: a 16x16 A tile
times a 16x8 B tile into a 16x8 f32 C tile, spread over a warp as register fragments (per lane,
A is 4 `.b32` registers of packed 16-bit pairs, B is 2, C is 4 f32). Lane l holds C's rows g and
g + 8, columns 2t and 2t + 1, where g = l / 4 and t = l % 4.

| IR | PTX |
|---|---|
| `RegFragment` | that many registers per fragment, per array entry; C starts at 0.0 |
| `LdmatrixLoad`, staged | `ldmatrix.sync.aligned.m8n8.x4` (A), `.x2.trans` / `.x4.trans` pair (B), `.x2` / `.x4` pair (B stored N x K) |
| `LdmatrixLoad`, from global | two `ld.global.nc.b16` per register in mma's lane map, packed with `mov.b32 {lo, hi}` |
| `MmaSyncPtx` | `mma.sync.aligned.m16n8k16.row.col.f32.{f16,bf16}.{f16,bf16}.f32`, C in place |
| `RegStore` | per lane, rows g and g + 8: the optional epilogue, a conversion to the buffer's dtype, and a `.v2` store when both values share a guard and the address is aligned; an atomic one (split K, each block adding its partial product) is one guarded `red.global.add` per value |
| `CpAsyncCopy` with a swizzle | the copy's 16 bytes go to the swizzled place of their first element |

A fragment array is indexed by a loop variable in the IR (`_b[_r0]`), and registers cannot be
indexed at run time, so a loop that indexes fragments is always unrolled. In `ldmatrix`, each
lane addresses one 8-element row of one of the 8x8 matrices: for A, row lane % 16 at k offset
8 * (lane / 16), which gives the four A registers in mma's order.

Shared tiles are **swizzled** against bank conflicts: element e of a 16-bit array lives at
`e ^ (((e >> s) & m) << 3)`, which permutes 16-byte chunks within a row group (B32: m = 1,
B64: 3, B128: 7; s = 6 unless the name says `@s`). The same function is applied on the
`cp.async` fill and on every `ldmatrix` read. When the register part of an index is a multiple
of 2^(s+3), the XORed bits come from the constant alone and the swizzle folds at compile
time; otherwise it is `bfe.u32`, `shl.b32`, `xor.b32`.

Small and odd shapes leave a tile in global memory (`staged=False`). Rows past M (A) or
columns past N (B) then read the operand's last row or column, and K past its end reads 0:
mma sums over K, so a duplicate there would count, while the clamped rows' results are never
stored (`RegStore`'s guards). The two 16-bit values a register holds are adjacent in memory for
A (and for a B stored N x K); where the facts put the pair in one aligned 32-bit word and no K
guard splits it, they load as that word, half the loads and no packing. ptxas then issues all
of a tile's loads ahead of the first `cp.async` wait, where with 16-bit loads it had moved some
behind it, a second trip to memory before the first mma: `c_f16_x_a_sdpa_b2h4` went from 1.02x
the reference's time to 0.71x, `c_f16_y_a_64x64x32x64` from 0.83x to 0.68x. The `RegStore` epilogue is a small function of the element, its
column in the tile (`__N__`) and names in scope: a bias load and add for `linear`, a relu.

All 9 f16 matmuls in `tests/problems` (64 to 512, 96x80x112, 100x70x50, batched, `linear` with
bias, relu) and both bf16 ones in `tests/problems_packed` pass, at 1.00x the reference's time.

### Attention on tensor cores

For f16 attention emmy keeps everything in registers between two mmas: S = q @ k.T into C
fragments, the online softmax on those fragments, then P @ v with P as the A operand. Three
statements do the softmax part.

| IR | PTX |
|---|---|
| `FragmentApply` | one f32 op per element (4 per lane): its arguments are fragments (element e), uniform scalars, per-row pairs (rows g and g + 8 pick one each), or a predicate over the element's absolute row and column, then any fused unary ops. In place (`O *= alpha`) it writes the fragment's own registers; otherwise its results are a new fragment |
| `FragmentRowReduce` | for each of the lane's two rows, its elements across all the chunk's fragments folded in order, then `shfl.sync.bfly.b32` by 2 and by 1: the 4 lanes that share a row end with the whole row's max (or sum) |
| `FragmentRepack` | two f32 C fragments (k 0-7 and 8-15) into one 16-bit A fragment, `cvt.rn.f16x2.f32 a, c[1], c[0]` per register: C's lane map and A's line up, so no data moves between lanes |

The causal mask is a `FragmentApply` `where(__frow < __fcol, -1e30, s)`. `__frow` and `__fcol`
are the tile origin plus the layout's offsets for the lane (g, g + 8; 2t, 2t + 1), so the
predicate is index arithmetic (`setp.lt.s32`) and the select is `selp.f32`. A key chunk loop
that holds such fragments is not unrolled whole, unlike the scalar attention loops (Loops):
each trip keeps dozens of fragments live, and the 256-key kernel unrolled spilled and ran
1.22x the reference's time, rolled 1.00x.

The 9 f16 attention problems in `tests/problems` (`t_s_*`: 1 to 8 heads, 64 to 256 keys, head
size 32 and 64, causal, a given scale, the softmax(q @ k.T) @ v pattern written out) all pass,
at 0.79x the reference's time and none above 1.01x. One of them, with an additive `attn_mask`,
is scheduled by emmy on the scalar path instead.

## Performance

Speed is measured with `tools/run_problems.py --iters 100`, the median of 100 launches after a
warmup. The baseline is Emmy's reference CUDA (`*.ref.cu`) for the same problem, under the same
launch, compiled to PTX with NVRTC. The NVRTC build was used only for this comparison and is
not part of the compiler.

The compiler itself takes milliseconds. In one Python process, `compile_file` takes a median of
3 to 4 ms per open-problem kernel and at most 0.08 s; over all 382 kernels the median is 4 ms,
90% take under 0.15 s, and the longest, about 2 s, are large f64 attentions compiled again to
fit the runner's limit on a module (TIMINGS.md, Compile time). A run of `compile.py` adds 0.3
to 0.4 s for starting Python and importing emmy. NVRTC took 0.1 to 0.4 s a run to turn the same kernels' reference CUDA into PTX.

| problem | first version | now | reference |
|---|---|---|---|
| m01_matmul_512 | 29.4 us | 15.0 us | 15.6 us |
| a01_attention | | 41.6 us | 74.3 us |
| a02_attention_128 | 72.4 us | 29.3 us | 29.3 us |
| r02_big_sum | 21.2 us | 8.8 us | 10.8 us |
| f01_rmsnorm | | 3.3 us | 4.8 us |
| w_f_gelu_mlp | 27.3 us | 10.9 us | 17.0 us |
| w_a_512x64 | 223.8 us | 170.6 us | 354.9 us |
| w_a_sdpa | | 21.1 us | 49.8 us |
| v_a_32x64 | | 12.9 us | 23.2 us |
| v_a_rect | | 33.4 us | 60.8 us |
| x_a_cross | | 27.3 us | 109.2 us |
| y_a_16x64x512x64 | | 193.1 us | 434.8 us |
| z_p_pow_frac_big | | 3.1 us | 4.7 us |
| geometric mean of time / reference, the first 66 problems | 1.12x | 0.90x | 1.00x |
| geometric mean of time / reference, all 147 with a reference | | 0.84x | 1.00x |

By category, over all 147: pointwise 0.98x, reductions 0.94x, matmul 0.94x, fused 0.88x,
attention 0.54x. Beyond f32: the 16 dtype problems with a reference time 0.97x, the 9 f16
matmuls on tensor cores 1.00x, the 9 f16 attention problems 0.79x, the open problems in f16,
f64 and i32 0.91x, attention and reductions in f16 0.85x and 0.91x, in f64 0.60x and 0.92x
(1.71x and 0.97x with `--exact-f64`), and the 24 problems of ops no other problem uses 1.00x
(about 3 us each, nearly all launch). The "now" and "reference"
columns come from two runs of both compilers, alternating, taking the lower time of each: the
runner's speed drifts by about 20% between sessions, so figures from different sessions do
not compare. Every problem's figures are in [TIMINGS.md](TIMINGS.md).

Two problems have no reference time: NVRTC rejects `v_p_log`'s reference source, and the
reference gets `x_p_fma_5000` (`x * y + z`, checked with zero tolerance) wrong, because nvcc
contracts it into one fma.

What closed the gap, in the order it was found by comparing our SASS with the reference's:

1. Trip-count-driven unrolling (above). The reductions were latency-bound on a single
   load in flight.
2. Load vectorization, enabled by hoisting and by divisor facts on addresses and counters.
3. Division by constants without a divide (above).
4. `.maxntid <block>, 1, 1`: the launch's block size, which CUDA's `__launch_bounds__` gives
   nvcc, lets ptxas budget registers for the real block (a02: 43.7 -> 29.4 us).
5. A cheaper `exp`: clamping the input removes the special-case checks around the correction,
   and `.ftz` removes ptxas's subnormal handling around `ex2`. That is about half the SASS per
   exp, with the same accuracy.
6. The attention loop rules (under Loops): vector loads for streamed rows, short key walks
   unrolled whole, and prefetching the next key's loads in the walks that stay rolled.
7. One fma for online softmax's `acc * alpha + v * beta` (above).
8. Scalar constants as immediates, and `pow` specialized to its exponent (under Memory and
   f32 math). A load fewer on the critical path took `f01_rmsnorm` from 4.8 to 3.3 us.
9. Accumulators that always hold equal values computed once (under Loops): half the exps
   in most attention kernels (`v_a_rect`: 58.0 -> 33.4 us).
10. For f64, the fma for f64 held in f32 (under Loops) and f64 reads rounded by the f64 unit
   and the integer ALUs side by side (under Data types): the four f64 SDPA kernels that were
   1.04x to 1.09x the reference's time now take 0.68x to 0.80x.
11. mma fragments read from global memory as 32-bit words (under Tensor cores):
   `c_f16_x_a_sdpa_b2h4` from 1.02x to 0.71x, `c_f16_y_a_64x64x32x64` from 0.83x to 0.68x.

None of the 336 problems with a reference time is more than 3% slower. With `--exact-f64`,
30 f64 attention kernels (1.1x to 2.9x) and 2 row maxima (1.6x) are: their IR computes in f64
(q @ k's products, a running max and its 64-bit shuffles), which
the RTX 5090 runs at 1/64 of the f32 rate, while the reference's CUDA declares every f64 value
`float`, as ptxc does by default. No f32 problem is slower beyond the noise. Kernels of about
3 us jump by 0.5 us now and then:
`x_p_outer_bcast` and `x_m_bmm_bcast` once read 1.18x and 1.16x, and 1.01x here.

Attention kernels with few blocks (`v_a_rect` runs 4 blocks of 256 threads) are bound by the
latency of each key's trip, and ptxas's schedule of that trip moves their time by tens of
percent on a one-instruction change. Knowing the scale as an immediate instead of a loaded
value, with the same instruction count, took `v_a_rect` from 41.6 to 58.0 us and
`y_s_1x4x128x64` from 37.5 to 41.6 us, and `y_a_16x64x512x64` from 340.7 to 201.3 us; over all
problems the geometric mean stayed at 0.85x. Moving each inner product down to just before
the softmax update that uses it, a source order ptxas might follow, was tried and dropped: it
helped `w_a_512x64` (169 -> 154 us) and slowed `x_a_causal` and `y_a_64x64x256x64`.

### After the hackathon: an L40S

(The first round of changes, as of commit `f830871`. The times now, and the race against the
winners, are in the [next section](#head-to-head-with-the-winners).)

The organizers' [write-up](https://kernelspace.substack.com/p/can-you-beat-nvcc-with-a-rust-ptx)
names the two winning compilers,
[shubham-jadhav-FiatLux/emmy-ptx-compiler](https://github.com/shubham-jadhav-FiatLux/emmy-ptx-compiler)
and [N00bcak/emmy-hackathon-2026](https://github.com/N00bcak/emmy-hackathon-2026): 1.34x and
1.24x faster than the organizers' nvcc build on the 257 hidden tests. It also says where that
came from: "shared work across lanes, re-tiled attention, fused sibling loops", changes to
the schedule, without which the two were 1.01x and 1.02x. ptxc as submitted kept Emmy's
schedule (the one exception: accumulators that always hold equal values, computed once), and
every thread computed every attention score.

The largest of those changes is what the first winner's design notes call lane blocking: in
a block of keys, each lane of a group computes the scores of one key, and all lanes then
fold every key. ptxc now does this too ([Lanes that share work](#lanes-that-share-work-lanespy)),
and numbers a Tile's cells so that a row fills a warp. One choice differs. The winner
updates the softmax once per block of keys, which is less arithmetic and rounds differently.
ptxc keeps the update per key, as the IR has it, and shares its exponentials by a replay, so
the outputs are the same bits with sharing on and off. That is what lets the simulator check
the rewrite exactly.

The hackathon's runner is gone, so these are from an NVIDIA L40S (sm_89) rented from Modal:
`compile.py` now, the submission (commit 5e09eb8) and the reference taking turns in one
container, each figure the lowest of 4 rounds of 100 launches.

| problem | submission | now | reference |
|---|---|---|---|
| a01_attention | 41.5 us | 6.0 us | 79.9 us |
| a02_attention_128 | 28.0 us | 4.8 us | 31.4 us |
| w_a_512x64 | 199.5 us | 22.7 us | 380.0 us |
| w_a_sdpa | 23.4 us | 7.0 us | 49.3 us |
| v_a_rect | 32.3 us | 8.5 us | 38.1 us |
| x_a_long_kv | 1152.3 us | 97.5 us | 1977.3 us |
| x_a_causal | 20.4 us | 8.6 us | 24.7 us |
| y_s_1x1x256x64 | 98.6 us | 43.2 us | 289.9 us |
| y_a_16x64x512x64 (not shared) | 228.3 us | 221.5 us | 432.7 us |
| c_f64_a01_attention | 713.7 us | 54.1 us | 1391.2 us |
| w_m_skinny (the hint) | 36.7 us | 14.5 us | 52.2 us |
| geometric mean of time / reference, 32 f32 attention problems | 0.55x | 0.20x | 1.00x |
| geometric mean of time / reference, all 147 f32 problems with a reference | 0.86x | 0.68x | 1.00x |
| geometric mean of time / reference, all 336 with a reference | 0.86x | 0.66x | 1.00x |

All 347 problems pass with both. Lane sharing changed the PTX of 50 problems (25 f32 and 25
f64 attention), and for each of them the simulator's outputs with and without sharing are the
same bits. The steps, the first three each raced against the one before on the 24 or 25
attention problems they apply to:

1. Scores shared, one lane a key (`share`): `a01` 41.5 -> about 19 us.
2. The replay, which takes the two exps out of every trip (`scan`), and loads in batches
   behind gates with cold blocks (`batch`): together 0.69x the time of step 1 over 24
   attention problems; `a01` 19.7 -> 8.0 us, `w_a_512x64` 88.4 -> 31.1 us.
3. Cells numbered so a row fills a warp, groups of 32 where Emmy's order gives 16 (`place`):
   0.94x over 25; `a01` 7.8 -> 6.0 us, `w_a_512x64` 31.2 -> 22.9 us.

4. `.minnctapersm 1` for launches of at most 16 blocks whose lanes share nothing (`hint`).
   The write-up lists it under what nvcc does not do: ptxas holds registers back so that
   several blocks fit a multiprocessor, and with few registers it issues one load at a time.
   With the hint the highest register of `w_m_skinny` (1 block) goes from R37 to R205, and
   its time from 36.7 to 14.5 us, with the same 272 instructions. Over the problems of more than 4 us that share no
   lanes it gave 0.94x the time with 1 block, 0.91x with 2 to 4, 0.98x with 5 to 16, and
   1.00x to 1.03x with 17 to 128, so 16 is the limit. Shared loops keep their own register
   budget: with the hint they took 1.00x to 1.02x.

What did not work: a gate without a cold block (ptxas moves the loads past it, and the gate
then only stops ptxas's own pipelining: `a02` 4.9 -> 5.5 us); `ld.volatile` to keep the
query's loads in the loop (7% slower over the 25); the hint on every launch of up to 128
blocks (0.99x over all problems, with about ten kernels 5% to 13% slower).

Two problems over 4.5 us are more than 3% slower than the reference on the L40S, where none
was on the RTX 5090: `c_i32_m01_matmul_512` (1.07x) and `c_f64_x_r_big_unpinned` (1.03x).
Both take the submission's time. They have not been looked into.

### Head to head with the winners

The section above ended without a comparison: the winners' figures were on other problems
and another GPU. Both winning compilers are public, and so, since the event, is the
organizers' hidden set (11 problems, `problems/hidden`). So they were raced:
`tools/gpu_runner.py` takes any script that prints PTX for an IR file, and each winner's
`compile.py` ran unchanged, at its repository's head, as an unprivileged user without network
access. Winner 1 is shubham-jadhav-FiatLux/emmy-ptx-compiler at `36a6138`, winner 2
N00bcak/emmy-hackathon-2026 at `26da042`.

**The first race** (ptxc as of the section above): ptxc passed all 347 of its problems and
the 11 hidden ones, winner 1 all but one, winner 2 238 of 347 (it does not take f16, f64 or
i32). On the hidden set 8 of the 11 problems run at the launch floor under every compiler,
and the one that tells them apart is attention: winner 1 6.5 us, ptxc 9.5, winner 2 11.4,
the reference 64.6. Over the 32 f32 attention problems winner 1 took 0.71x ptxc's time, and
elsewhere in f32 the two were level. So the answer then was no: on what the hackathon
measured, winner 1 was the faster.

**What winner 1 did that ptxc did not**, read from its design notes and from what its
`--report` says of each kernel, and what was taken from it, each step raced on the 33
attention problems (ptxc's time over winner 1's after it):

1. The softmax updated once for a block of keys, the normaliser as parts (`block`): 1.26x.
   ptxc had kept the IR's update per key for the sake of equal bits; that costs two
   multiplies and an fma a key and sum, against one fma.
2. `.minnctapersm 1` for shared kernels too, the gates left out, and the blocks unrolled
   where registers allow (`hint`, `unroll`): 1.13x. ptxc had the hint only for kernels
   without sharing, because with the gates it gained nothing there. The gates were the
   reason.
3. Rows of 22 cells given 32 lanes (`pad`): `y_a_16x64x512x64` 222 -> 23 us, which the mean
   over 33 feels: 1.05x.
4. Several lanes for a key stored by rows (`split`): 1.00x. Up to 16 blocks unrolled where
   the limit had been 8: 0.98x.
5. Rows in two parts where 32 lanes do not fit (`pad`): 0.97x.

How each works is under [Lanes that share work](#lanes-that-share-work-lanespy). ptxc kept
what it had and winner 1 lacks: cells renumbered so that a row fills a warp (winner 1 shares
`a01` in groups of 16 lanes, ptxc in 32: 4.2 against 6.2 us), f64 and f16 kernels shared the
same way, and a mode that changes no bit (`--disable block+split`).

**The second round.** That race left ptxc level with winner 1 over the f32 problems (0.98x
its time) and behind it on 16 of the 36 that take over 4.5 us. Those 16 were gone through
one by one, with winner 1's `--report`, both compilers' machine code, and a rule for what to
keep: a frozen copy of the compiler as the baseline, every change behind a switch and a
narrow condition, and after each change a race of all 358 problems, baseline against
candidate. A change stayed only if no problem over 4.5 us was more than 3% slower. Three
changes failed that and were narrowed or redone: the tree in registers for large trees (one
kernel 6% slower), idle threads given a quarter of the range each (1.5x slower), and two
patches a thread with neighbours paired (1.26x slower). What stayed:

| the cause | the rewrite | kernels it changes |
|---|---|---|
| a block's weights read one key a load | `tight`: four keys' weights a vector load | 25 |
| the smaller part of a row all in one block | `mix`: the parts take turns; parts of 4 lanes | 3 |
| one element a load in long sums | `deal`, `chains`: runs of 4, four partials | 3 |
| a store and a barrier a level of a small tree | `tree`: folded in registers | 124 |
| two exps where one is exp(0) | `oneexp` | 19 |
| a launch's idle threads | `spread`: 4 lanes a cell | 1 |
| every thread of a tiled matmul computing | `jam`: half of them, two patches each | 5 |
| at most 16 blocks unrolled | `unroll` up to 64, `keep` | 25 |

How each works is under [Lanes that share work](#lanes-that-share-work-lanespy) and
[Rewrites outside attention](#rewrites-outside-attention). Of the 16, 14 are now level with
winner 1 or ahead of it; the two that are not are below.

**The race now**, six compilers in one run on an L40S, 4 rounds: ptxc, ptxc as it was at the
first race, the submission, the two winners and the reference, on 358 problems.

| | ptxc | winner 1 | winner 2 | ptxc at the first race | ptxc as submitted |
|---|---|---|---|---|---|
| problems passed, of 358 | 358 | 357 | 249 | 358 | 358 |
| time / reference, the 11 hidden problems | 0.78x | 0.80x | 0.84x | 0.79x | 0.97x |
| `h_a1_attention_96`, the hidden attention problem | 5.6 us | 6.7 us | 11.6 us | 5.6 us | 56.5 us |
| `h_m1_matmul_256`, a hidden matmul | 4.8 us | 5.6 us | 5.4 us | 5.4 us | 5.4 us |
| time / reference, the 32 f32 attention problems | 0.13x | 0.14x | 0.27x (31) | 0.14x | 0.55x |
| time / reference, the 149 f32 problems | 0.62x | 0.64x | 0.75x (144) | 0.63x | 0.86x |
| faster than the reference, over the 240 all six pass | 1.37x | 1.33x | 1.19x | 1.36x | 1.12x |
| ptxc's time over this compiler's, f32 problems | | 0.96x | 0.82x | 0.98x | 0.72x |
| ptxc's time over this compiler's, all it passes | | 0.89x | 0.87x | 0.99x | 0.73x |

Of the 35 f32 problems that take ptxc or winner 1 over 4.5 us, ptxc is faster by more than
3% on 17, slower on 2 and within 3% on 16 (0.84x over those 35). Against its own first-race
self no problem over 4.5 us is more than 3% slower, and 25 are faster. TIMINGS.md has every
table.

**Where winner 1 is still ahead**:

* `m01_matmul_512` (15.1 against 13.8 us). Both now compute two patches a thread on half the
  block. What is left has not been found; winner 2 takes 13.0 us with a third layout.
* `x_a_cross` (20.3 against 19.0 us). Both share its rows of 11 cells in parts of 8 and 4
  lanes. What is left has not been found.

None of this ranks the compilers as the organizers did. Their figures (winner 1 1.34x and
winner 2 1.24x faster than their nvcc build) are over 257 tests that are not published, on
an RTX 5090. These are 358 problems of which 347 are this repository's own, on an L40S,
against NVRTC's build of the reference.

## Testing

* `tools/run_problems.py` runs `submit.py`'s exact check (compile with `compile.py`, assemble,
  run under meta.json's launch, compare with `expected.npz`) over many problems.
* `tests/problems/` holds 332 problems generated by `tools/generate.py` from
  `tests/expressions_variants.py`, `tests/expressions_cross.py` and `tests/expressions_ops.py`:
  new shapes and ops in all five categories. They include odd
  sizes, 3-D and outer broadcasts, every renderable elementwise op (`sin`/`cos` included),
  composite activations (mish, elu, hardswish), unpinned (multi-block, atomic), column,
  middle-axis and 2^20-element reductions, a scan (`cumsum`), batched, skinny, split-K,
  transposed, `einsum` and `linear` matmuls, layer and RMS norms, SwiGLU, SDPA with batch and
  heads, causal SDPA, cross and long-KV attention, and 19 more attention shapes (`y_*`) with
  short and long key walks in both layouts.
* The third batch (`x_*`) found two gaps, both fixed: `sin`/`cos`, and the `Select` statement
  that small matmuls and causal attention use. A line `x = torch.randn(...) * 4` in a spec
  declares the input `x` only: the generator feeds it plain `randn` and drops the arithmetic,
  so specs keep all computation in the final expression.
* The fourth batch (`y_*`) holds the attention shapes the two loop rules above were worked out
  on: both layouts, 16 to 512 keys, 32 to 512 threads per block. Among them was a 256-key SDPA
  that ran 1.7x slower than the reference before the row-streaming rule.
* The sixth batch (`d_*`) covers the other data types: f16, f64, i32 and i64 pointwise ops,
  conversions, reductions, an f16 softmax and layer norm. bf16 and bool problems are in
  `tests/problems_packed` (`tests/expressions_packed.py`). The seventh batch (`t_m_*`) holds the
  tensor-core matmuls, the eighth (`t_s_*`) f16 attention on tensor cores. The ninth (`c_*`,
  `tests/expressions_cross.py`) is the 15 open problems with every input in f16, bf16, f64 or
  i32, and the 49 attention and reduction problems in f16 and f64; it found the gaps
  listed under Data types.
* The tenth batch (`u_*`, `tests/expressions_ops.py`) takes the ops no earlier problem used:
  cat, stack, roll, a 3-d transpose, expand, repeat_interleave, tril/triu, chunk, index_select,
  embedding, gather, conv1d, and the comparisons and bool combines `>=`, `<`, `==`, `!=`, `&`,
  `|`, in f32, f16, f64 and i32 and inside reductions. It found one gap, fixed: index_select,
  embedding and gather index by `(int)` of a computed value, a `CastExpr` the index compiler
  did not take. It also found three ops emmy itself traces wrong, so its reference fails too,
  and they are left out: `torch.arange` and `torch.eye` come back as the input they are
  combined with (`x * arange(n)` traces as `x * x`), and a 3-d `permute` as a reshape.
* `tests/test_compiler.py` runs offline (`python -m unittest discover -s tests`): every kernel of
  every problem compiles to its meta.json launch contract, gives the same PTX on every run
  (nothing may depend on Python's string hashing), and assembles with `ptxas` when one is found;
  bad input stops the compiler with a message; `cse.py` merges a repeat and keeps one whose
  source changed or that follows a label. For lane sharing: a row fills a warp, the slots fit
  static shared memory, every gate keeps a load, switching `share` off leaves no trace, and
  four attention kernels give the bits of the unshared kernel in the simulator with `block`
  and `split` off and each other rewrite off in turn (one has threads without a cell, one
  its rows in two parts, one its keys stored by rows). The rewrites that regroup sums are
  checked against the problems' tolerances: the softmax by block, lanes that share a key, a
  row of 22 cells on 32 lanes, a row in two parts, and which loops are unrolled. The rewrites
  that only move work are checked for equal bits in the simulator with each off: weights
  side by side, parts mixed, a tree in registers, one exp of two, two patches a thread. A
  long sum dealt in vectors and idle threads joining the cells are checked against the
  problems' tolerances. For the other rewrites: which launches get `.minnctapersm`, a `roll`
  that reads only inside its buffer, and a rewrite that fails being left out. The tests set `PTXC_STRICT=1`, so on the
  repo's own kernels a rewrite that fails is a failure, not a fallback.
* `ptxsim/` (added after the hackathon) runs a module's PTX without a GPU: every thread of
  the launch on numpy, the outputs compared with `expected.npz` (`python tools/simulate.py`).
  It shares no code with ptxc. It also reports what a GPU leaves undefined and a run on a
  GPU may never show: an access outside a buffer or misaligned, shared memory read before it
  is written or while a `cp.async` fills it, shared accesses no barrier orders, a shuffle
  from an absent lane, a register read before it is written. All 393 kernels pass in it (382
of this repository's problems and the 11 of the hidden set).
  It found two kinds of read outside a buffer, both harmless on the runner and both fixed:
  fragment reads past the last row of an operand in f16 attention on tensor cores (now
  clamped), and the candidates a `roll` loads and does not select (now one load at the
  selected index). `--stats` counts the instructions a thread executes, which is work, not
  time.
* `tools/gpu_runner.py` (added after the hackathon) runs problems on a GPU rented from Modal
  as `submit.py` ran them on the organizers' runner, and races several compilers in one
  container: `--compiler "compile.py,compile.py --disable batch,tools/reference.py"`.
  `tools/reference.py` is Emmy's CUDA through NVRTC.
* The fifth batch (`z_*`) takes powers by constants: `x ** 2`, `** -2`, `** -0.5`, `** 0.5`,
  `** 2.2` and `** 3` (the last three on 2^18 elements), the mean of `x ** 1.5`, and RMS and
  L2 norms written with `x.pow(2)`. `tools/pow_sweep.py` runs 27 exponents on the GPU, with
  zeros, infinities, NaN and subnormals among the inputs, and checks `pow`'s special cases
  against C's `pow`.

## Limits

* Of the statements marked `*` in TASK.md, the `mma.sync` tensor-core ones are implemented
  (above, for the m16n8k16 layout); `Select` too. TMA (`TmaLoad`, mbarriers) needs a tensor map
  built on the host, which the runner cannot pass; `wgmma` needs sm_90a, and the runner is an
  RTX 5090 (sm_120); carried state (`Pre`/`Carry`), a `FragmentApply` argument read from
  global memory per element (an attention bias, which emmy did not emit for any problem here),
  block-scaled fp4 and byte-slab loads are not implemented either.
* f8 and other narrow dtypes are not supported; f64 is computed in f32 unless `--exact-f64`
  is given, and f64 transcendental functions are computed in f32 either way (above).
* Lane sharing needs a row of the Tile on aligned groups of at least 4 lanes. Kernels that
  split the keys across threads share nothing: 4 of the 32 f32 attention problems. Kernels
  with data other than f32 share lanes as they did in December: no hint, no unrolled blocks,
  no lanes sharing a key.
* With the default switches, results differ in rounding from the IR's order of operations
  wherever a sum is regrouped: attention (`block`, `split`), long cooperative sums (`deal`,
  `chains`) and cells spread over idle threads (`spread`). `--disable
  block+split+deal+chains+spread` keeps the order. The other rewrites change no bit.
* An unrolled shared loop can make a large module: 64 blocks of `y_s_1x1x256x64` are 0.9 MB
  of PTX and take a second to compile, where the loop took 0.1 s.
* The limits of the new rules (128 blocks for the hint where lanes share, 64 unrolled blocks,
  32 registers to spare, 64 bytes of a row a lane, 64 trips for a sum to be dealt, 12 values
  for a tree in registers) were set on an L40S with one ptxas, on this repository's
  problems. `.minnctapersm 1` lets a block take a multiprocessor's whole
  register file, so on a GPU with fewer multiprocessors than the launch has blocks (128 at
  most where lanes share) the blocks run in turns.
* An unknown statement, op or dtype stops the compiler with a message on stderr and a nonzero
  exit, and never produces wrong PTX silently.
