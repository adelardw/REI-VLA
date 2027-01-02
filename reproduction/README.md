# Reproduce Joint LIBERO

This directory contains the data preparation, training, checkpoint selection and rollout code for the [Joint LIBERO results](../results/joint-libero/). Run the commands from the repository root. No server directories, private launchers or tracking accounts are required. The rank-8 archive, earlier prototypes and other datasets used different pipelines.

## 1. Check the reported results offline

```bash
bash reproduction/run.sh verify
```

This uses only Python 3.11+ and the committed tables. It checks episode uniqueness, train and validation demonstration IDs, loss averages, the learning rate at every validation, checkpoint selection, suite totals, test success, merge counts and language checks. It prints a paired comparison. Each row uses the minimum Val FM of that particular run. A recorded digest links results to an adapter file. Recomputing a weight digest requires the file itself.

To replay the stopping decision from the 68,600 pairs, install NumPy 1.26.4 and run the following command.

```bash
bash reproduction/run.sh stops
```

All nine completed seed 503 and 607 runs in this export stop at the recorded check. Seed 401 followed a different review schedule. The current rule would change the minimum selected in three of its twelve runs. All three belong to the historical comparison outside the final 18 runs. The [recorded endpoints](recorded_401.json) preserve the actual validation horizon available for each historical selection.

## 2. Install the training environment

Use a Linux host with a BF16-capable NVIDIA GPU, an EGL-capable driver, Git, curl, libGL and Python 3.12. The training setup used PyTorch 2.14.1 with CUDA 13.0, torchvision 0.29.1 and Transformers 4.57.6. A prebuilt environment with the same PyTorch pair can skip the PyTorch install. The main repository requirements serve the standalone model examples. Use a separate environment for the simulator.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r reproduction/requirements.txt
python -m pip check
mkdir -p reproduction/local
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git reproduction/local/LIBERO
git -C reproduction/local/LIBERO checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
bash reproduction/run.sh smoke
```

The smoke test uses tiny random VLMs on CPU, runs the training loss, backward pass, AdamW update and action generation for the nine backbone and policy combinations, and reloads the minimum-loss and peak-SR snapshots. It requires no model download. Set `LIBERO_ROOT` to an absolute path for an existing checkout of that revision. The launcher writes the simulator configuration under `reproduction/local/`. Set `PYTHON` to select an interpreter explicitly.

## 3. Rebuild the inputs

```bash
bash reproduction/run.sh fetch
bash reproduction/run.sh prepare
bash reproduction/run.sh inputs
```

The downloader checks the sizes and digests of 22 files from [NVIDIA LIBERO LeRobot v3](https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3/tree/e5907374380b8f96511957e6ba5582be52a1e179). The files contain one scene camera, metadata and parquet rows. Budget about 1 GiB for these sources, another 3 GiB for derived inputs and additional disk for each backbone and run. The data are subject to the source dataset's terms.

* [Split](fixtures/split.json) assigns complete demonstrations to training and held-out loss evaluation. Every task has five held-out demonstrations. Normalization uses training frames only, separately per suite.
* Training uses 1,493 demonstrations and **229,637 distinct starts per epoch**. Each valid start includes eight consecutive actions in one demonstration. Sampling shuffles all starts jointly, with a deterministic permutation for each epoch. Video frames are decoded on demand.
* The 16 evenly spaced positions per demonstration in the preparation script are anchors for the fixed loss probes only. The main probe uses 200 matched pairs, four phases and four shared noise/time draws. The old single-phase probe remains a diagnostic. The small [probe fixture](fixtures/probes.npz) contains indices, random draws and field digests. Both probes reconstruct images from the source videos.
* [RGB conversion](rgb.py) uses two small lookup tables from [synthetic YUV frames](fixtures/make_rgb.py). They reproduce the historical x86 training and ARM diagnostic conversions, including their different rounding. The raw images are excluded from Git.
* The 80 custom validation states are frozen in [validation.npz](fixtures/validation.npz). The 2,000 official test states come from the pinned LIBERO checkout. The input check verifies each start and compares the 96 entries of [inputs.json](inputs.json) against the reconstructed files and official state arrays. The SHA-256 of that manifest is `9b47fdd19e9236535d75718a60b4f6064220de31f5617b1b715709d1a74621ba`.

Training and evaluation fail on an unexpected fingerprint. Keep the pinned NumPy version and the manifest unchanged. Validation and official test starts cover the same tasks as training. This measures generalization to initial conditions within known tasks.

## 4. Train or resume one run

Use an explicit backbone download on the training host. Choose `smol`, `qwen` or `pali`. [The trial file](trials.json) pins the model revision, parameter budget, optimizer, checks and seeds for each run. Each train invocation runs only the named trial. To list the keys offline run `bash reproduction/run.sh list`.

```bash
bash reproduction/run.sh backbone smol
KEY=libero-joint/smol/lora/503-r24-ffn24-drop05
bash reproduction/run.sh train "$KEY"
```

For the corresponding Dense AE run use `libero-joint/smol/dense/503-pi05-state`. Replace `smol` in the key with `qwen` or `pali` after downloading that backbone. Set `MODEL_HUB` to an absolute Hugging Face hub cache directory to reuse local snapshots. Training and evaluation load local model files only.

The trainer uses BF16 SDPA with FP32 trainable parameters. For action target a, noise e and t drawn from Beta(1, 1.5), the input is e + t(a − e). Flow matching minimizes mean squared error against a − e across all eight actions and seven coordinates. An optimizer step uses eight observations. The linear warmup and cosine schedule reach the final rate at step 229,637. Extensions keep that rate. Set `REI_MICROBATCH` from 1 to 8 if needed. The batch is split before a single update. A different microbatch can change numerical rounding and dropout masks.

| Recipe | Peak LR | Warmup | LoRA |
|---|---:|---:|---|
| Dense AE | 2.5e-5 | 45,927 | Frozen VLM, dense expert projections, adaptive normalization, continuous state |
| Seed 401 ReiVLA + FFN | 7e-5 | 34,446 | QKV and FFN, rank and alpha 24, zero B bias |
| Seeds 503 and 607 ReiVLA + FFN | 7e-5 | 34,446 | Same rank and alpha with 5% input dropout on LoRA during updates |

Only `dense/*-pi05-state` and `lora/*-r24-ffn24*` enter the final comparison. Use [the recorded recipes](recipe.py) for these models. The older uniform-rank example in `examples/matched.py` builds different policies.

[Recipe construction](recipe.py) checks trainable parameter counts. The historical SmolVLM2 FFN runs initialized all attention adapters before the MLP adapters. The replay keeps this order to preserve the random draws. The public model still attaches the selected projections through `target_modules` by default.

### Checkpoints and stopping

The archived trial fields `min_epochs` and `review_steps` do not impose a minimum duration. The [trainer](train.py#L68-L86) checks the stopping rule at each validation for seeds 503 and 607. Seed 401 uses the recorded endpoint.

Each validation saves an adapter snapshot, train and validation FM by demonstration, and 80 single-step Euler rollouts. The trainer keeps `best_loss.pt` and `best_sr.pt` independently. Earlier steps win exact ties. The test uses only `best_loss.pt`. The peak validation SR and the ten-step Euler validation are diagnostics.

For 503 and 607, each new check after four earlier measurements compares the latest four checks to the best Val FM preceding them. [The rule](convergence.py) resamples the five validation pairs within each of 40 tasks 1,000 times. It stops for overfitting if all four paired 95% intervals show train FM decreasing and validation FM increasing. A plateau requires all four validation intervals to lie within ±1% of the reference. Checks continue up to 344,456 updates. For 401, the last recorded validation takes precedence. The trainer does not attempt to replay unvalidated updates after an interrupted run.

Results go to `reproduction/full/runs/$KEY/`. The latest resume file includes AdamW state. Creating `reproduction/PAUSE` requests a pause at the next safe check. Remove the flag and rerun the same training command to resume. Completed episodes are reused only when the step, seed, start hash, weight hash and Euler count match. Set `REI_EPOCH_ARCHIVE` to an absolute storage directory **before** training to hold intermediate snapshots elsewhere. Keep the same setting when resuming or evaluating a later step. The trainer retains the snapshots needed for selection.

## 5. Re-evaluate weights

```bash
bash reproduction/run.sh evaluate "$KEY" --split loss
bash reproduction/run.sh evaluate "$KEY" --split validation
bash reproduction/run.sh evaluate "$KEY" --split test
bash reproduction/run.sh evaluate "$KEY" --split validation --mode merged
bash reproduction/run.sh evaluate "$KEY" --split validation --mode reverse
bash reproduction/run.sh evaluate "$KEY" --split validation --repeat 2
```

By default, the evaluator reads your training run and checks the chosen adapter against the original validation record. For a test with a later checkpoint, append `--selection later`. The six historical sensitivity tests used the checkpoint after the minimum nearest a relative Val FM increase of 4.5%. Use `--step NUMBER` for a named validation snapshot. A separate output folder under `reproduction/evaluation/` is keyed by trial, step, digest, mode and repeat. Reusing the same repeat number resumes that evaluation.

The main simulator protocol settles for ten neutral actions, observes the scene camera, instruction and state, takes one Euler step and executes six of the eight predicted actions before replanning. The four episode limits are 220, 280, 300 and 520 actions. Validation has two starts per task. The held-out test has 50 per task and 500 per suite. See the [rollout loop](epochs/worker.py).

### Text and inference

```bash
Q=libero-joint/qwen/lora/401-r24-ffn24
bash reproduction/run.sh evaluate "$Q" --split text
bash reproduction/run.sh evaluate "$Q" --split timing
```

Use the Qwen backbone and its trained adapter first. The text test compares ten first-action prompts and ten scene descriptions before and after reverse LoRA. For Qwen it also decodes ten prompts with the action adapters on, separately and merged. The timing command repeats the synchronized Qwen measurements, including prefill, a reused prefix, text timing and parameter storage. See [measurements and SmolVLM2 timing commands](../results/inference/README.md).

### Limits of a rerun

The repository includes observations, recipes and hashes. Original adapter binaries are excluded. If you have an original tested file, append `--published /absolute/path/to/adapter.pt` to the corresponding evaluation command. This validates the hash against the public results, checks the configuration, step, trainable names, tensor dimensions and input fingerprint, and requires no previous local run. Otherwise train from the pinned backbone. Fresh runs can differ across GPU kernels, simulator versions and microbatch schedules. An exact historic speed measurement also depends on the original hardware load. Historical weight hashes are identifiers, not expected outputs of retraining.

## Follow-up at equal training exposure

Run these commands from the repository root with Python 3.11 and NumPy. They check the original export and recompute [the follow-up tables](../results/joint-libero/followup/README.md), [final checks](../results/joint-libero/final/README.md) and [selection analysis](../results/joint-libero/publication/README.md). All four commands run offline on CPU.

```bash
bash reproduction/run.sh verify
bash reproduction/run.sh followup
bash reproduction/run.sh final_checks
bash reproduction/run.sh publication
```

The two rules answer different questions. One chooses the lowest validation flow matching loss separately for each run. The other fixes 114,819 updates of eight examples, or 918,552 observations. If the two rules choose the same snapshot, both tables use one set of outcomes. A fixed checkpoint can precede or follow a run's loss minimum. Seed 401 has no LoRA dropout. Seeds 503 and 607 use 5%. Differences in learning rate, warmup and trainable parameters remain.

A fresh simulation requires a trained adapter, its matching backbone and the prepared data from sections 2–4. The repository contains numeric observations and checkpoint digests. The authors' checkpoint binaries are separate. To replay your own step 114,819 on 2,000 official starts, use the training key and archive created by the trainer. For example, run the following for the Qwen3-VL pair.

```bash
bash reproduction/run.sh evaluate libero-joint/qwen/dense/503-pi05-state --split test --step 114819
bash reproduction/run.sh evaluate libero-joint/qwen/lora/503-r24-ffn24-drop05 --split test --step 114819
```

For an original snapshot held outside the archive, append `--published /absolute/path/to/epoch_114819.pt`. The evaluator checks the SHA-256 against the recorded history. Full tests use one Euler update. The trainer's separate ten-update diagnostic uses only 80 validation starts.

For part of the fixed-step evaluation we ran several independent LIBERO environments on the same GPU. Each process took a different task, reused the same read-only CUDA weights and processed one observation at a time. Each new helper had to match all 56 action values from the parent process on a fixed validation frame with the same noise before taking a task. This check covers one input. The original evaluator checked the completed records against the checkpoint digest, initial state and action seed for each episode. The commands above replay the tasks sequentially.

### Inference and repeatability

Run the five modes in separate processes on a single visible CUDA GPU. The following example uses locally trained seed 503 checkpoints and validates their digests against the corresponding training records. Replace `qwen` with `pali` or `smol` for the other backbones.

```bash
bash reproduction/run.sh profile_policy qwen dense --local
for mode in original repeat merged reverse
do
    bash reproduction/run.sh profile_policy qwen "$mode" --local --validation
done
```

Omit `--local` for an original snapshot with a published digest. Use `--weights` to specify its path. New measurements go under `reproduction/evaluation/profile`. Use a new `--output` directory for an independent rerun. `repeat` is a second unmerged run. `merged` and `reverse` call the public `merged_for_inference` method. All modes preserve text generation. The four REI modes also run on the 80 fixed validation starts when `--validation` is present.

Action latency includes prefill and one Euler update, with inputs already on the GPU. Separate calls measure prefill and reuse of the unchanged prefix. The script warms up on four calls, then measures three passes over ten held-out scenes. Greedy generation uses two prompts per scene and a limit of 40 new tokens. It times the first logits and successive tokens with CUDA synchronization. The memory report separates PyTorch allocations at load, merge, action and text generation. Other processes on the device can affect latency. The compressed records contain token IDs and normalized actions. They omit raw camera frames and decoded answers.
