---
name: learning-train-cluster
description: >-
  Submit a training job from the `/Users/shanmugamr/learning` repo (or any of
  its chapter subdirectories) to the `cw-dfw` Slurm cluster via `cog`. Use
  when the user asks to run, submit, launch, or train on cw-dfw / "the
  cluster" / "DFW" from this learning repo. Handles the LearningProfile
  preconditions: `.git` initialization, multi-GPU torchrun semantics, and
  reading back the logs to verify the run.
---

# Run the learning repo on cw-dfw

This skill submits jobs from `/Users/shanmugamr/learning` (or its chapter
subdirectories) to the `cw-dfw` cluster via [`cog`](https://github.com/...).
The repo uses the **learning** cog profile (defined in
`/Users/shanmugamr/cog/src/cog/repo_profiles/learning.py`), which expects a
git repo containing a `requirements.txt` and pins the base image to
`nvcr.io/nvidia/pytorch:26.04-py3`.

The cluster registration lives in `~/.cog/clusters/cw-dfw.yaml`. You don't
need to look it up — cog resolves it from the `--cluster-name cw-dfw` flag.

## When to use

Trigger when the user asks anything like:

- "Run this on the cluster" / "submit this to cw-dfw" / "train on DFW"
- "Run chapter 1 / chapter 2 / Chapter2-DataParallel-RoPE on N GPUs"
- "Re-run the training" (in a session where they've been editing this repo)

Don't use for local training (`python -m train.train` on the laptop), or for
any repo other than `/Users/shanmugamr/learning` and its subdirectories.

## Step 1 — Choose the right `--repo`

Determine which subtree the user wants to submit. Common ones in this repo:

| User says | `--repo` path |
| --- | --- |
| "the learning repo" / "chapter 1" / unspecified | `/Users/shanmugamr/learning` |
| "chapter 2" / "DDP" / "RoPE" | `/Users/shanmugamr/learning/Chapter2-DataParallel-RoPE` |
| "chapter 5" / "MoE" / "mixture of experts" | `/Users/shanmugamr/learning/Chapter5-MOE` |
| (other chapter subdirs) | `/Users/shanmugamr/learning/<dir>` |

If unclear, `ls /Users/shanmugamr/learning/` and ask which subtree.

## Step 2 — Pre-flight checks (BEFORE running `cog submit`)

Cog's LearningProfile requires a git repo at the `--repo` path. The chapter
subdirectories are commonly not yet initialized.

```bash
# Confirm a git root exists. If not, init one.
ls -la <REPO_PATH>/.git 2>/dev/null || (
  cd <REPO_PATH> && \
  git init && \
  git add -A && \
  git commit -m "Initial commit"
)
```

Do NOT run `git init` at `/Users/shanmugamr/learning` if a chapter
subdirectory is the actual target — init in the chapter directory itself.

## Step 3 — Pick the launch command

**Single-GPU** (chapter 1, or any single-process script):

```
python -m train.train --num-steps 1000 --batch-size 16
```

**Multi-GPU on one node** (chapter 2 onwards, DDP via torchrun):

```
python -m torch.distributed.run --standalone --nproc_per_node=N -m train.train --num-steps 500 --batch-size 8
```

**Important — use `python -m torch.distributed.run`, NOT bare `torchrun`.**
The base image's `torchrun` shebang points at the container system Python,
which does not see packages installed into the venv (transformers,
datasets). Invoking via `python -m torch.distributed.run` uses the venv's
Python so workers see all packages. (The LearningProfile does not install a
torchrun shim like the Megatron profile does.)

**Mixture of experts** (chapter 5 — add the MoE flags to any launch command).
MoE is enabled by `--num-moe-experts`; it works with data, tensor, and pipeline
parallelism (but **not** `--sequence-parallel`, which the trainer rejects):

```
python -m torch.distributed.run --standalone --nproc_per_node=N -m train.train \
  --num-moe-experts 8 --moe-router-topk 2 \
  --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 \
  --num-steps 500 --batch-size 8 --seq-len 256
```

Useful MoE flags: `--num-moe-experts`, `--moe-router-topk`,
`--moe-ffn-hidden-size`, `--moe-aux-loss-coeff`, `--moe-layer-freq`
(`1`=all layers MoE, `N`=every Nth). Verify the run logs `MoE: 8 experts, top-2,
…` near the top and that the per-step `aux` metric stays near `1.0` (balanced
routing) while `loss` decreases.

**MoE + tensor parallelism: prefer `--dropout 0.0`.** Routing must be identical
across the TP group (mismatched routing makes each expert's row-parallel
all-reduce see a different token count → NCCL hang). The trainer broadcasts the
replicated params at startup and the MoE layer broadcasts the routing decision
each step (absorbs bf16 last-bit differences between GPUs), so TP no longer
crashes; use `--dropout 0.0` so the activations stay identical too. Look for
`[TP] broadcast N replicated params` in the logs. Pure data/pipeline parallel MoE
is fine with dropout on. MoE + `--sequence-parallel` is rejected outright.

**Multi-node** (if needed in future):

```
python -m torch.distributed.run \
  --nnodes=$NNODES --node_rank=$NODE_RANK \
  --nproc_per_node=$GPUS_PER_NODE \
  --rdzv_id=$JOB_ID --rdzv_backend=c10d \
  --rdzv_endpoint=$MASTER_ADDR:29500 \
  -m train.train ...
```

## Step 4 — Submit

```bash
cog --pretty submit \
  --repo <REPO_PATH> \
  --cluster-name cw-dfw \
  --run-name <descriptive-run-name> \
  --command '<LAUNCH_COMMAND from step 3>' \
  --gpus <N> \
  --time 01:00:00 \
  --partition interactive
```

Notes:

- `--gpus N` must match `--nproc_per_node=N` in the launch command.
- `--run-name` is the stable label; runs sharing a name share artifact
  paths on the cluster. Use distinct names per experiment.
- `--partition interactive` is the right default for short runs (< 2 h).
  For longer runs use `--partition batch`.
- The first job to use a `--repo` warms the env cache (~3 min for
  `uv pip install -r requirements.txt`). Subsequent submits hit the cache
  and skip env setup entirely.

**Always run `--dry-run` first** if the submission shape is unusual (new
chapter, new GPU count, new partition). The dry-run prints the resolved
plan without consuming cluster resources.

## Step 5 — Read the result

`cog submit` (without `--dry-run`) blocks until the job ends and prints a
JSON payload. Extract:

- `job.state` — must be `"completed"`
- `job.slurm_exit_code` — must be `"0:0"`
- `job.job_id` — needed for the log fetch below

`job.stdout` in the payload is usually empty; the real logs live on the
cluster.

```bash
cog logs slurm \
  --run-name <run-name> \
  --job-id <JOB_ID> \
  --cluster-name cw-dfw \
  --stream stdout \
  --lines 100
```

For a multi-GPU run, verify the very first lines include
`Distributed run: world_size=N` to confirm DDP initialized correctly.
For any run, confirm the loss is *decreasing* across steps — if loss is
flat or NaN, something is wrong with the model/dataset/init, not with the
cluster submission.

## Step 6 — Report back to the user

Summarize concisely:

- Slurm job id and node
- Final state (completed / failed)
- World size (for multi-GPU runs)
- Loss trajectory (start → end) and tok/s throughput
- Path to checkpoints (under
  `/lustre/fsw/portfolios/coreai/users/shanmugamr/agents-space/runs/<run-name>/checkpoints/`)

## Common gotchas

| Symptom | Cause | Fix |
| --- | --- | --- |
| `REPO_INVALID: Not inside a git repository` | `--repo` path has no `.git` | `git init && git add -A && git commit -m "Initial commit"` in that directory |
| `Repo does not match the learning profile; missing: requirements.txt` | Wrong `--repo` path (parent vs chapter dir) | Point `--repo` at the directory that actually contains `requirements.txt` |
| Worker processes fail with `ModuleNotFoundError: No module named 'transformers'` | Used `torchrun` directly instead of `python -m torch.distributed.run` | Switch to `python -m torch.distributed.run` |
| Training hangs or NCCL errors at `init_process_group` | `--gpus` mismatch with `--nproc_per_node` | Make them equal |
| `JOB_FAILED` with `OUT_OF_MEMORY` | Per-rank batch too large for H100 80GB | Lower `--batch-size`; remember global batch = `batch_size * world_size` |

## Reference paths

| Thing | Path |
| --- | --- |
| Cluster scratch root | `/lustre/fsw/portfolios/coreai/users/shanmugamr/agents-space` |
| Cached `.sqsh` image | `<scratch>/images/3b951a44e16ec372.sqsh` (pytorch:26.04-py3) |
| Workspace sync | `<scratch>/workspaces/learning/<workspace_hash>/repo` |
| Env (venv) | `<scratch>/envs/learning/<recipe_hash>/.venv` |
| Run artifacts | `<scratch>/runs/<run-name>/{checkpoints,logs,tensorboard,slurm}` |
| Slurm logs | `<scratch>/runs/<run-name>/slurm/<job_id>.{out,err}` |
| HF cache (shared across runs) | `<scratch>/hf-cache/{datasets,transformers}` |

## Example invocations

**Chapter 1, single GPU, 1000 steps:**

```bash
cog --pretty submit \
  --repo /Users/shanmugamr/learning \
  --cluster-name cw-dfw \
  --run-name transformer-v1-train \
  --command 'python -m train.train --num-steps 1000 --batch-size 16' \
  --gpus 1 --time 01:00:00 --partition interactive
```

**Chapter 2 DDP, 4 GPUs, 500 steps:**

```bash
cog --pretty submit \
  --repo /Users/shanmugamr/learning/Chapter2-DataParallel-RoPE \
  --cluster-name cw-dfw \
  --run-name transformer-v2-ddp-4gpu \
  --command 'python -m torch.distributed.run --standalone --nproc_per_node=4 -m train.train --num-steps 500 --batch-size 8' \
  --gpus 4 --time 01:00:00 --partition interactive
```

**Chapter 5 MoE, 4 GPUs data-parallel, 8 experts top-2, 500 steps:**

```bash
cog --pretty submit \
  --repo /Users/shanmugamr/learning/Chapter5-MOE \
  --cluster-name cw-dfw \
  --run-name chapter5-moe-dp4 \
  --command 'python -m torch.distributed.run --standalone --nproc_per_node=4 -m train.train --num-moe-experts 8 --moe-router-topk 2 --num-layers 4 --d-model 512 --num-heads 8 --d-ff 1024 --seq-len 256 --num-steps 500 --batch-size 8 --log-every 20' \
  --gpus 4 --time 01:00:00 --partition interactive
```
