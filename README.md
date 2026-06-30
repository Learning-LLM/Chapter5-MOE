# Chapter 4 — Pipeline Parallelism (1F1B)

## Contents

- [What changed vs. chapter 3](#what-changed-vs-chapter-3)
- [Part 1 — Why pipeline parallelism](#part-1--why-pipeline-parallelism)
  - [The pipeline bubble](#the-pipeline-bubble)
- [Part 2 — Splitting the model across stages](#part-2--splitting-the-model-across-stages)
- [Part 3 — Parallel state: the 3-D rank layout](#part-3--parallel-state-the-3-d-rank-layout)
- [Part 4 — Point-to-point communication](#part-4--point-to-point-communication)
  - [Autograd across the stage boundary](#autograd-across-the-stage-boundary)
- [Part 5 — The 1F1B schedule](#part-5--the-1f1b-schedule)
  - [GPipe vs 1F1B, step by step (3 GPUs)](#gpipe-vs-1f1b-step-by-step-3-gpus)
  - [Interleaved (virtual) pipeline parallelism](#interleaved-virtual-pipeline-parallelism)
- [Part 6 — Training-loop changes](#part-6--training-loop-changes)
- [Putting it together](#putting-it-together)

---

## What changed vs. chapter 3

Chapter 3 split each **layer** across GPUs (tensor parallel) and sharded the
**batch** across replicas (data parallel). Pipeline parallelism is the third
axis: it splits the model **by depth** — different GPUs own different *layers*.

| Area | Chapter 3 | Chapter 4 |
| --- | --- | --- |
| Parallelism | TP + SP + DP | **+ pipeline parallel (PP)** along model depth |
| [`model/parallel_state.py`](model/parallel_state.py) | TP/DP groups | **+ PP groups**, 3-D `tp·dp·pp` layout, `next/prev` stage ranks |
| [`model/pipeline_parallel.py`](model/pipeline_parallel.py) | — | new — p2p send/recv + the **1F1B schedule** |
| [`model/transformer.py`](model/transformer.py) | whole model on every TP rank | **stage-sharded**: `pre_process`/`post_process`, `set_input_tensor()` |
| [`model/config.py`](model/config.py) | — | `pipeline_model_parallel_size`, `num_layers_per_stage` |
| [`train/trainer.py`](train/trainer.py) | one batch / step | **micro-batches** streamed through the pipe; loss logged on last stage |
| [`train/train.py`](train/train.py) | — | `--pipeline-model-parallel-size`, `--num-microbatches` |

The model math, RoPE, dataset, TP/SP collectives, and mixed precision are
unchanged from chapter 3.

---

## Part 1 — Why pipeline parallelism

Tensor parallelism is bandwidth-hungry: every layer does an all-reduce, so it
only scales well *inside* one NVLink node. When a model is too deep to fit even
after TP+SP, you instead cut the **stack of layers** into contiguous chunks and
put each chunk on a different GPU (or different node). A micro-batch flows
through stage 0 → stage 1 → … → stage P−1; only a single activation tensor
crosses each stage boundary, so the communication is tiny compared to TP.

```
            stage 0            stage 1            stage 2            stage 3
input ──► [layers 0-1] ──h──► [layers 2-3] ──h──► [layers 4-5] ──h──► [layers 6-7] ──► loss
GPU:          0                  1                  2                  3
```

Only the hidden state `h` (shape `(B, S, D)`) is sent between stages — one
send/recv per boundary per micro-batch.

### The pipeline bubble

The catch: if you naively run one batch, stage 1 sits idle while stage 0 works,
then stage 2 idles while stage 1 works, etc. With `P` stages, only `1/P` of the
GPUs are busy at any instant — terrible utilization.

The fix is to chop the global batch into `m` **micro-batches** and keep them
in flight at once, so several stages compute simultaneously. The idle time at
the start (filling the pipe) and end (draining it) is the **bubble**. Its
fraction of total time is approximately:

```
bubble fraction ≈ (P - 1) / (m + P - 1)
```

So you want `m ≫ P`. With `P = 4` and `m = 8` the bubble is `3/11 ≈ 27%`; with
`m = 32` it drops to `3/35 ≈ 9%`. This is why [`train/trainer.py`](train/trainer.py) warns when
`num_microbatches < pipeline_model_parallel_size`.

---

## Part 2 — Splitting the model across stages

Each rank builds **only its slice** of the network. The
[`Transformer`](model/transformer.py) constructor takes `pre_process` / `post_process` flags
(defaulted from the pipeline rank):

- **First stage** (`pre_process`): owns the token embedding. It embeds
  `input_ids` and (with SP) scatters the sequence.
- **Last stage** (`post_process`): owns the final norm + LM head and computes
  the loss.
- **Every stage**: owns `num_layers / pp` contiguous transformer blocks and the
  (cheap, replicated) RoPE tables.

`forward()` branches on the stage ([`model/transformer.py`](model/transformer.py#L112-L150)):

```python
if self.pre_process:
    x = self.token_embedding(input_ids)   # first stage embeds tokens
    x = self._maybe_shard_sequence(x)
else:
    x = self.input_tensor                 # other stages start from the received hidden

for block in self.blocks:                 # this stage's slice of the depth
    x = block(x, cos=cos, sin=sin, attn_mask=attn_mask)

if not self.post_process:
    return x                              # hand the hidden state to the next stage
x = self.final_norm(x)
return self.lm_head(x)                     # last stage produces logits
```

The hidden state coming from the previous stage is stashed by
[`set_input_tensor()`](model/transformer.py#L84-L91), which the schedule calls before each forward.
`input_ids` is passed to **every** stage (it is tiny) so each stage can derive
`seq_len`, the device, and the causal mask — but only the first stage actually
embeds it.

---

## Part 3 — Parallel state: the 3-D rank layout

[`initialize_model_parallel()`](model/parallel_state.py#L49) now builds **three** group families.
Ranks are ordered with TP **innermost**, DP in the middle, PP **outermost**
(Megatron's `tp-dp-pp` order). For indices `(pp, dp, tp)`:

```
global_rank = pp · (dp_size · tp_size) + dp · tp_size + tp
```

Example — `world_size = 8`, `tp = 2`, `pp = 2`, so `dp = 2`:


```
                 DP MODEL REPLICA 0                 DP MODEL REPLICA 1
              ┌───────────────────────┐         ┌───────────────────────┐
  TP RANK 0:  │  0   === pp ==>    4  │         │  2   === pp ==>    6  │
              │-----------------------│         │-----------------------│
  TP RANK 1:  │  1   === pp ==>    5  │         │  3   === pp ==>    7  │
              └───────────────────────┘         └───────────────────────┘
                 ↑                 ↑               ↑                 ↑
              PP RANK 0       PP RANK 1         PP RANK 0       PP RANK 1
  PP rings (carry activations forward / grads back):  0─4   1─5   2─6   3─7
  DP rings (average grads):  0─2  1─3  (stage 0)   4─6  5─7  (stage 1)
```

[`get_pipeline_model_parallel_next_rank()`](model/parallel_state.py#L230) / `prev_rank()` resolve the global
ranks of the adjacent stages from the per-process pipeline rank list, and
[`is_pipeline_first_stage()`](model/parallel_state.py#L220-L228) / `is_pipeline_last_stage()` gate the
embedding / LM-head logic.

### Group counts and ranks (TP=2, PP=2, DP=2 — 8 GPUs)

Chapter 3 had two axes (TP, DP); now there are **three**. With `world_size = 8`,
`tensor_model_parallel_size = 2`, `pipeline_model_parallel_size = 2` (so `dp = 2`):

| Concept | Count | Meaning |
| --- | --- | --- |
| **TP groups** | 4 | `[0,1] [2,3] [4,5] [6,7]` — each pair splits one *stage's* weights |
| **TP ranks** | 2 | Which weight shard you hold inside the pair (`0` or `1`) |
| **PP groups** | 4 | `[0,4] [1,5] [2,6] [3,7]` — the stages of one model, in order |
| **PP ranks** | 2 | Which stage you are: `0` = embedding+first layers, `1` = last layers+LM head |
| **DP groups** | 4 | `[0,2] [1,3] [4,6] [5,7]` — gradient-sync groups |
| **DP ranks** | 2 | Which batch shard you train on (`0` or `1`); used by `DistributedSampler` |

Every GPU sits in exactly **one TP group, one PP group, and one DP group**:

| GPU | PP rank (stage) | TP group | TP rank | DP group | DP rank |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | [0,1] | 0 | [0,2] | 0 |
| 1 | 0 | [0,1] | 1 | [1,3] | 0 |
| 2 | 0 | [2,3] | 0 | [0,2] | 1 |
| 3 | 0 | [2,3] | 1 | [1,3] | 1 |
| 4 | 1 | [4,5] | 0 | [4,6] | 0 |
| 5 | 1 | [4,5] | 1 | [5,7] | 0 |
| 6 | 1 | [6,7] | 0 | [4,6] | 1 |
| 7 | 1 | [6,7] | 1 | [5,7] | 1 |

**How to think about each axis** — every GPU is a point in a 3-D grid
`(pp, dp, tp)`, and each "group" is the set of GPUs you get by holding two of the
three coordinates fixed and varying the third:

- **TP group** (fix `pp, dp`, vary `tp`) — GPUs that split **one stage of one
  replica** on the **same data**. GPUs 0 and 1 together are stage 0 of replica 0;
  neither alone is. TP collectives (all-gather / reduce-scatter) run *inside*
  forward/backward. *Same data, different weights.*
- **PP group** (fix `dp, tp`, vary `pp`) — the **stages of one model**, in depth
  order. `[0,4]` means GPU 0 (layers 0–3, shard 0) feeds its hidden state to GPU 4
  (layers 4–7, shard 0). They exchange **activations forward / gradients backward**
  via p2p. *Same data, different layers.*
- **DP group** (fix `pp, tp`, vary `dp`) — GPUs holding the **same stage and the
  same weight shard**, but fed **different batch shards**. GPU 0 and GPU 2 are both
  (stage 0, shard 0); after backward they **average gradients** so the replicas
  stay in sync. *Same weights, different data.*

So reading GPU 4's row: it is **stage 1** (second half of layers), **TP rank 0**
(first weight shard of that stage), and **DP rank 0** (first batch shard). Its
collaborators are GPU 5 (TP partner — other shard of the same layers), GPU 0 (PP
partner — sends it activations), and GPU 6 (DP partner — averages its gradients).
Three partners, one per axis. The global batch is `batch_size × dp = batch_size × 2`,
and each step streams `num_microbatches` micro-batches through the 2 stages.

A handy sanity check: **TP pairs and DP pairs never overlap.** GPUs 4 and 5 share
data but hold different weights (TP) → they talk *during* the step; GPUs 4 and 6
share weights but see different data (DP) → they talk *after* the step. Mixing
those two up is the classic bug (you average gradients across a TP pair and silently
corrupt training).

---

## Part 4 — Point-to-point communication

[`model/pipeline_parallel.py`](model/pipeline_parallel.py) wraps NCCL p2p into four primitives:

| Function | First stage | Last stage | Otherwise |
| --- | --- | --- | --- |
| [`recv_forward`](model/pipeline_parallel.py#L88-L101) | returns `None` | recv hidden from prev | recv hidden from prev |
| [`send_forward`](model/pipeline_parallel.py#L103-L115) | send hidden to next | no-op | send hidden to next |
| [`recv_backward`](model/pipeline_parallel.py#L117-L130) | recv grad from next | returns `None` | recv grad from next |
| [`send_backward`](model/pipeline_parallel.py#L132-L144) | no-op | send grad to prev | send grad to prev |

Plus two **fused** ops used in the steady state — `send_output_tensor_fwd_recv_grad_bkwd`
and `send_grad_bkwd_recv_input_tensor_fwd` — so a stage sends one tensor and receives the
next in a single [`batch_isend_irecv`](model/pipeline_parallel.py#L37-L86). Batching all directions into one call
avoids the classic "everyone sends, nobody receives" deadlock.

**The p2p runs on the pipeline group** (not the world group). Mixing
world-group p2p with sub-group collectives corrupts NCCL state; keeping p2p and
the DP grad all-reduce on consistent communicators is required (see
[Part 7](#part-7--gotchas-learned-the-hard-way)).

### Autograd across the stage boundary

This is the elegant part. The tensor returned by `recv_forward` is created with
`requires_grad=True`, so it is a **leaf** of this stage's autograd graph:

1. Forward: `output = stage(input_tensor)` builds a graph from `input_tensor`.
2. The next stage backprops and sends back `grad_output` (the gradient w.r.t.
   the hidden it received — which *is* our `output`).
3. [`backward_step`](model/pipeline_parallel.py#L217-L240) calls
   `torch.autograd.backward(output, grad_tensors=grad_output)`. Autograd fills
   `input_tensor.grad` and accumulates this stage's parameter grads.
4. We ship `input_tensor.grad` to the previous stage with `send_backward`.

The **last stage** has `grad_output = None`: its `output` is the scalar loss, so
`backward(loss)` starts with the implicit gradient `1.0`. No hand-written
gradient math anywhere — the framework stitches the per-stage graphs together
through the p2p'd leaf tensors.

---

## Part 5 — The 1F1B schedule

[`forward_backward_pipelining_without_interleaving()`](model/pipeline_parallel.py#L243) implements Megatron's
default **one-forward-one-backward** schedule. Each stage runs three phases
(let `warmup = P − stage − 1`):

1. **Warmup** — `warmup` forwards, filling the pipe. Activations are stashed.
2. **Steady state** — alternate **1 forward + 1 backward**. After each forward
   we immediately backprop the *oldest* in-flight micro-batch, so the number of
   stored activations stays bounded (this is the whole point of 1F1B).
3. **Cooldown** — `warmup` backwards, draining the pipe.

```python
num_warmup = min(pp_size - pp_rank - 1, num_microbatches)

for _ in range(num_warmup):                       # fill
    inp = recv_forward(...)
    out = forward_step(...);  send_forward(out)
    stash(inp, out)

inp = recv_forward(...)
for i in range(num_remaining):                    # steady: 1F + 1B
    out = forward_step(...)
    grad = send_output_tensor_fwd_recv_grad_bkwd(out)        # send my fwd, get a bwd
    stash(inp, out)
    inp_old, out_old = pop_oldest()
    in_grad = backward_step(inp_old, out_old, grad)
    inp = send_grad_bkwd_recv_input_tensor_fwd(in_grad)     # send my bwd, get next fwd

for _ in range(num_warmup):                       # drain
    inp_old, out_old = pop_oldest()
    grad = recv_backward(...)
    send_backward(backward_step(inp_old, out_old, grad))
```

The fused `send_output_tensor_fwd_recv_grad_bkwd` is what keeps 1F1B efficient: the
gradient it receives belongs to an **earlier** micro-batch than the forward it
just sent (FIFO ordering through the pipe), which is exactly the oldest stash we
pop. With `pp_size = 1` this whole function degenerates to a plain
forward/backward loop.

### GPipe vs 1F1B, step by step (3 GPUs)

GPipe and 1F1B push the **same** `m` micro-batches through the **same** `P`
stages and finish in the **same** wall-clock time. They differ only in *when*
each backward runs — and therefore in *how much activation memory* the early
stages must hold.

Every diagram below uses **3 GPUs (`P = 3`)** and **8 micro-batches (`m = 8`)**.
Conventions:

- One column = one time step. A forward and a backward each take one step, and
  inter-stage transfer is treated as free.
- `Fk` / `Bk` = forward / backward of micro-batch `k`; `··` = idle (bubble).
- A backward can only start after the **next** stage has sent its gradient, so
  reading the columns left→right shows gradients walking back **one stage per
  step** — they never teleport to GPU0.

#### Schedule A — GPipe: all forwards, then all backwards

Each stage runs *all* its forwards (stashing every activation), then *all* its
backwards:

```
time  1   2   3   4   5   6   7   8   9   10  11  12  13  14  15  16  17  18  19  20
GPU0  F0  F1  F2  F3  F4  F5  F6  F7  ··  ··  ··  ··  B0  B1  B2  B3  B4  B5  B6  B7
GPU1  ··  F0  F1  F2  F3  F4  F5  F6  F7  ··  ··  B0  B1  B2  B3  B4  B5  B6  B7  ··
GPU2  ··  ··  F0  F1  F2  F3  F4  F5  F6  F7  B0  B1  B2  B3  B4  B5  B6  B7  ··  ··
      └─────────── fill ───────────┘        └────────── drain ──────────┘
```

How to read it:

- **Forwards cascade diagonally** (top-left). GPU1 cannot start `F0` until GPU0
  has produced it (t1→t2); GPU2 waits on GPU1 (t2→t3). That diagonal is the pipe
  *filling*.
- GPU2 (last stage) finishes its last forward `F7` at t10 and only **then** begins
  the backward pass — GPipe holds every backward until all forwards are done. It
  backprops **oldest-first** (`B0`, since `F0` arrived first), at t11. (The
  micro-batch order of the backwards is technically a free choice in GPipe —
  gradients only accumulate, so the sum is commutative — but oldest-first is the
  natural loop order and matches the 1F1B schedule below.)
- **Backwards cascade diagonally the other way.** `B0` is computed on GPU2 at t11,
  arrives at GPU1 at t12, and GPU0 at t13 — one stage per step. This is the point
  the old diagram hid: a gradient does **not** reach GPU0 the instant the last
  stage produces it.
- The two `··` triangles (top-right, bottom-left) are the **bubble** — GPUs idle
  while the pipe fills and drains.

#### The drawback: activation memory grows with `m`

To run `Bk`, a stage must keep micro-batch `k`'s activations alive from its
forward until its backward. In GPipe, GPU0 finishes forwarding `F7` at t8 but
cannot begin *any* backward until t13 (no gradient has returned yet), so across
t8–t12 it must hold **all eight** micro-batches at once:

```
time  1   2   3   4   5   6   7   8   9   10  11  12  13  14  15  16  17  18  19  20
GPU0  F0  F1  F2  F3  F4  F5  F6  F7  ··  ··  ··  ··  B0  B1  B2  B3  B4  B5  B6  B7
held  1   2   3   4   5   6   7   8   8   8   8   8   7   6   5   4   3   2   1   0    (peak = m = 8)
```

The earliest stage is the worst case — its activations live the longest. Peak
activation memory on stage 0 is proportional to **`m`**. That is GPipe's central
tension: the very knob that shrinks the bubble (more micro-batches) blows up
memory.

#### Schedule B — 1F1B: backprop as early as possible

1F1B keeps the identical fill and drain, but the moment the first gradient comes
back it interleaves **one forward + one backward** per step, popping (and freeing)
each activation as soon as its backward runs:

```
time  1   2   3   4   5   6   7   8   9   10  11  12  13  14  15  16  17  18  19  20
GPU0  F0  F1  F2  ··  ··  B0  F3  B1  F4  B2  F5  B3  F6  B4  F7  B5  ··  B6  ··  B7
GPU1  ··  F0  F1  ··  B0  F2  B1  F3  B2  F4  B3  F5  B4  F6  B5  F7  B6  ··  B7  ··
GPU2  ··  ··  F0  B0  F1  B1  F2  B2  F3  B3  F4  B4  F5  B5  F6  B6  F7  B7  ··  ··
      └warm┘      └──────────── steady (1F1B) ────────────┘      └ cooldown ┘
                  warmup length = P − stage − 1
```

Same schedule, collapsed to the **phase** each GPU is in at each step — `F` =
warmup (forward-only, filling the pipe), `FB` = steady state (1F1B: it alternates
one forward and one backward each step), `B` = cooldown (backward-only, draining),
`··` = idle (not started yet, or already finished):

```
time  1   2   3   4   5   6   7   8   9   10  11  12  13  14  15  16  17  18  19  20
GPU0  F   F   FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  B   B   B   B
GPU1  ··  F   FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  B   B   ··
GPU2  ··  ··  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  FB  ··  ··
```

Read any column top-to-bottom to see the whole pipeline's state at that instant.
The forward-only (`F`) and backward-only (`B`) bands shrink toward the last stage,
so **GPU2 is pure `FB`** — the deepest stage has no warmup or cooldown of its own,
and is the first to reach (and last to leave) the steady state. The early stages
carry the bubble: GPU0 spends the most time outside `FB`. (Within a band a GPU can
still idle on a given step — e.g. GPU0 at t4–t5 — as the op diagram above shows;
the band marks the *phase*, not that every step is busy.)

Trace the **first gradient** — same diagonal, no teleporting:

- GPU2 does `F0` (t3) then immediately `B0` (t4): the last stage owns the loss,
  so it backprops at once (warmup = 0).
- `B0` walks back one stage per step: GPU1 at t5, GPU0 at t6.
- That round trip is exactly why GPU0 idles at t4–t5. Its `P − 1 = 2` warmup
  forwards (`F0, F1`) keep it busy, but the first gradient's round trip is longer
  still, so a small bubble remains. **It is paid once** — from `B0` on, a gradient
  lands every step and GPU0 alternates F/B (the fully packed `F3 B1 F4 B2 …`
  steady region) with no further stalls until cooldown.

Now the memory. GPU0 runs `B0` at t6 and frees micro-batch 0 *before* forwarding
`F3` at t7. Each later forward is matched by a backward that frees an activation,
so GPU0 never holds more than `P` micro-batches even though `m = 8`:

```
time  1   2   3   4   5   6   7   8   9   10  11  12  13  14  15  16  17  18  19  20
GPU0  F0  F1  F2  ··  ··  B0  F3  B1  F4  B2  F5  B3  F6  B4  F7  B5  ··  B6  ··  B7
held  1   2   3   3   3   2   3   2   3   2   3   2   3   2   3   2   2   1   1   0    (peak = P = 3)
```

Notice the `held` row oscillates around `P = 3` forever instead of climbing to
`m`: that is the 1F1B invariant, and it is exactly what `input_tensors.pop(0)`
after every steady forward enforces in the code.

#### Same bubble, bounded memory

Line the two grids up: **both finish at t20.** Same makespan, same bubble, same
throughput — the entire difference is the `held` row (peaks at `m = 8` for GPipe,
flat at `P = 3` for 1F1B).

| | GPipe | 1F1B |
| --- | --- | --- |
| Makespan (this example) | 20 steps | 20 steps |
| Bubble fraction | `(P−1)/(m+P−1)` = 2/10 = 1/5 | **same** = 1/5 |
| Peak activations (stage 0) | `m` = 8 | **`P` = 3** |
| As `m` grows | grows with `m` | stays `≈ P` |

With `m = 8, P = 3` the saving is 8 vs 3, and the scaling is `m` vs `P`: at
`m = 64, P = 4`, GPipe must stash **64** micro-batches on stage 0 while 1F1B
stashes **4**. That is why 1F1B is the production default — you get GPipe's bubble
with bounded activation memory, which in turn lets you raise `m` to shrink the
bubble *without* running out of memory.

The code maps directly onto Schedule B: the warmup loop is the `··`-padded
`F`-only prefix, `send_output_tensor_fwd_recv_grad_bkwd` in the steady loop is the F/B
interleave that waits for the diagonal gradient, and the cooldown loop drains the
last `warmup` backwards.

### Interleaved (virtual) pipeline parallelism

We do **not** implement this in chapter 4 — plain 1F1B is enough to learn the
mechanics — but it is the next lever Megatron pulls to shrink the bubble, so it
is worth understanding at a high level.

**The idea.** In plain 1F1B each GPU owns **one contiguous block** of layers
(one stage). The bubble `(P−1)/(m+P−1)` is fixed once `P` and `m` are chosen.
Interleaving (a.k.a. *virtual pipeline parallelism*, VPP) cuts the model into
`v` times more chunks than there are GPUs and hands each GPU **several smaller,
non-contiguous chunks** — its *virtual stages* / *model chunks*. With `P = 4`
and a virtual size `v = 2`, the 8-layer model becomes **8 virtual stages**, and
each GPU owns two of them, interleaved round-robin:

```
            chunk 0 (1st pass over the GPUs)      chunk 1 (2nd pass)
GPU 0:  vstage 0  →  layers 0-1                vstage 4  →  layers 4-5
GPU 1:  vstage 1  →  layers 2-3                vstage 5  →  layers 6-7   (example
GPU 2:  vstage 2  →  layers 4-5                vstage 6  →  ...           with more
GPU 3:  vstage 3  →  layers 6-7                vstage 7  →  ...           layers)

forward of a micro-batch:  G0.v0 → G1.v1 → G2.v2 → G3.v3 ─┐  (wrap around)
                           G0.v4 → G1.v5 → G2.v6 → G3.v7 ─┘ → loss
```

A micro-batch now sweeps the GPUs **`v` times** (once per chunk), wrapping from
the last GPU back to the first between chunks.

**Why it helps.** Each chunk is `1/v` the size, so its forward/backward is
`1/v` as long. The pipe fills and drains in proportionally smaller units while
the total compute is unchanged, so the bubble shrinks by roughly a factor of
`v`:

```
bubble fraction ≈ (P − 1) / (v·m + P − 1)      ( ≈ 1/v smaller than plain 1F1B )
```

**The cost.** Each micro-batch crosses GPU boundaries `v×` more often, so you
pay `v×` more point-to-point sends/recvs (more, smaller activation transfers).
This only pays off when the inter-stage links are fast (NVLink / fast IB) and
`m` is a multiple of `P`. Megatron overlaps that extra p2p with compute
(`overlap_p2p_comm`) to hide most of it.

**How Megatron implements it** (high level — see
[`megatron/core/pipeline_parallel/schedules.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/schedules.py)):

- **The model is a *list* of chunks.** Instead of one module, each rank holds
  `model = [chunk_0, chunk_1, …]` (one `nn.Module` per virtual stage) and a
  matching list of data iterators. `get_transformer_layer_offset()` in
  `transformer_layer.py` computes which global layers a `(pp_rank, vp_stage)`
  pair owns via `offset = vp_stage · total_virtual_chunks + pp_rank ·
  num_layers_per_virtual_rank` — the interleaved (round-robin) layout above.
- **`forward_backward_pipelining_with_interleaving()`** replaces the
  non-interleaved schedule. It builds a **schedule lookup table** mapping every
  `virtual_microbatch_id → (microbatch_id, model_chunk_id)`, where
  `total_num_microbatches = num_microbatches · num_model_chunks`. Forward walks
  chunk ids **upward** (`0,0,0,1,1,1,…`); backward walks them in **reverse**
  (`model_chunk_id = num_model_chunks − 1 − id`).
- **`microbatch_group_size_per_vp_stage`** controls how many contiguous
  micro-batches run on one chunk before switching to the next chunk (the
  `0,0,0,1,1,1` grouping in the table). It must lie in `[P, M]`; that grouping
  is what keeps the steady state packed.
- **Longer warmup.** `get_pp_rank_microbatches()` computes a larger
  `num_warmup_microbatches` (more forwards in flight before the first
  backward), since several chunks must be primed before 1F1B can begin.
- **Same p2p plumbing.** Communication still rides the pipeline group with the
  fused send/recv primitives from [Part 4](#part-4--point-to-point-communication);
  the only change is that the activation handed off the last GPU **wraps back
  to the first GPU** to start the next chunk, and there are `v×` as many such
  hand-offs.

So interleaving reuses everything in this chapter — stage sharding, p2p,
autograd-across-the-boundary, the 1F1B steady state — and just adds a second
index (`model_chunk_id`) and a schedule table on top.

---

## Part 6 — Training-loop changes

[`_train_pipeline()`](train/trainer.py#L258) replaces the single-batch step with a schedule call:

- **Micro-batches.** One optimizer step now consumes `num_microbatches`
  micro-batches. A persistent [`_infinite_microbatches`](train/trainer.py#L127-L146) iterator feeds them; all
  stages in a DP replica share the same sampler seed, so micro-batch `m` is
  identical on every stage (first stage embeds its tokens, last stage scores its
  labels — they line up).
- **Loss scaling.** `forward_step` returns `loss / num_microbatches` for the
  backward, so the gradients accumulated across micro-batches equal the mean
  over the global batch.
- **Gradient sync.** After the schedule, [`sync_gradients`](train/distributed.py) averages grads across
  the **DP** group exactly as in chapter 3 — PP needs no extra grad sync
  because the p2p'd boundary gradients already connect the stages.
- **Logging from the last stage.** The loss only exists on the last stage, so
  the last-stage `dp=0,tp=0` rank prints the metrics directly (no cross-stage
  collective — see Part 7).
- **Precision.** The pipeline path uses bf16 activations (no `GradScaler`), so
  the cross-micro-batch gradient accumulation stays simple.

Checkpoints are written **per stage** (`step_N_pp{stage}.pt`) by each stage's
`dp=0,tp=0` rank, since each stage holds a different slice of the weights.

---

## Putting it together

Representative 8-GPU run with **TP=2, PP=2, DP=2** (entrypoint
[`train/train.py`](train/train.py), loop [`train/trainer.py`](train/trainer.py)):

```bash
cd Chapter4-PipelineParallel
pip install -r requirements.txt

torchrun --standalone --nproc_per_node=8 -m train.train \
    --tensor-model-parallel-size 2 \
    --pipeline-model-parallel-size 2 \
    --num-microbatches 8 \
    --num-steps 300 --batch-size 8 --seq-len 256 \
    --num-layers 8 --d-model 512 --num-heads 8 --d-ff 2048
```

What happens:

1. Eight processes build the `tp·dp·pp = 2·2·2` groups. Ranks `0-3` are stage 0
   (embedding + layers 0-3), ranks `4-7` are stage 1 (layers 4-7 + LM head).
2. Each optimizer step streams **8 micro-batches** through the 2-stage pipe with
   the 1F1B schedule; global batch = `8 × 8 × 2 = 128` sequences.
3. The last-stage `dp0,tp0` rank logs the DP-averaged loss.

Verified loss trajectories on `cw-dfw` (H100×8), all healthy (start ≈ `ln(vocab) ≈ 10.8`):

| Config | start → end (loss) | throughput |
| --- | --- | --- |
| PP=2 (2 GPUs) | 10.28 → 6.40 (200 steps) | ~180k tok/s |
| TP=2 · PP=2 · DP=2 | 10.37 → 5.98 (300 steps) | ~340k tok/s |
| TP=2 · SP · PP=2 · DP=2 | 10.44 → 6.84 (200 steps) | ~325k tok/s |

With sequence parallelism on, the inter-stage hidden state is sequence-sharded
(`(B, S/tp, D)`); the schedule sizes its p2p buffers accordingly.

When even PP+TP+DP is not enough, the next levers are
[**interleaved (virtual) pipeline**](#interleaved-virtual-pipeline-parallelism)
stages to shrink the bubble further (sketched in Part 5), **context
parallelism**, and **FSDP** — topics for later chapters.

Reference implementation: [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
(`megatron/core/pipeline_parallel/{schedules,p2p_communication}.py`,
`megatron/core/parallel_state.py`).
