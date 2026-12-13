# REI-VLA: Turn Your VLM into a Robot Policy

**One decoder for language and continuous actions.** REI-VLA adapts the vision-language model you already have. A robot state and a noisy action chunk become extra tokens. The VLM's own decoder turns them into a velocity field. Its original language head stays available for questions and short plans.

[Architecture & equations](docs/attention.md) · [Results](docs/results.md) · [More measurements](docs/supplement.md) · [Data](results/README.md) · [Replay](docs/assets/trajectory.mp4) · [По-русски](docs/ru.md)

```python
policy = VLARei0(vlm, dict(r=8, alpha=8))

actions = policy.sample(state, inputs, H=8, steps=1)

tokens = policy.generate_text(
    text_inputs,
    max_new_tokens=48,
    use_lora=False,
)
```

The wrapper adds **1.70M–3.48M trainable parameters** in the three eight-state configurations below. It needs action training or a compatible checkpoint before it can predict useful actions. This repository ships code and measurements. Weights and datasets are separate.

![REI-VLA uses one VLM decoder for a cached image and instruction, action suffixes and a separate native text pass](docs/assets/rei.svg)

**Explore the models.** Open [docs/index.html](docs/index.html) locally after cloning. Switch between four architectures, inspect the attention mask and compare speed with success. GitHub displays the static diagrams inline.

## Why use the VLM itself?

A separate action expert learns its own transformer blocks. REI-VLA reuses the attention and FFN weights in the VLM. Rank-8 LoRA updates Q, K and V for the image–instruction prefix and the continuous suffix. One prefill produces the layer-wise cache. Each Euler step runs only state and action tokens through the decoder.

| Method | Prefix | Action computation | Evidence |
|:--|:--|:--|:--|
| [REI-VLA](vla_rei0.py) | QKV LoRA | Same VLM decoder | Paired rollouts |
| [ProjectedAE](projected_ae.py) | Frozen | Separate decoder with projected K/V | Paired rollouts |
| [ActionExpert](docs/assets/native.svg) | Frozen | Native K/V and head layout | Implementation checks |
| [AlternatingReiVLA](docs/assets/lele.svg) | LoRA at L layers | Expert at E layers | Implementation checks |

[Actions as Language (VLM2VLA)](https://vlm2vla.github.io/) represents movements in natural language. REI-VLA predicts continuous chunks using flow matching. The [π₀](https://arxiv.org/abs/2410.24164) action expert motivates the comparison. ProjectedAE is our own matched-budget baseline. [Attention equations and RoPE details →](docs/attention.md)

## What worked

At one Euler step on familiar tasks, REI-VLA completed **292/606 (48.2%)** paired starts versus **220/606 (36.3%)** for ProjectedAE. It led in four of six backbone–suite comparisons. At this setting the median relative increase in chunk latency across the six comparisons was **6.6%**.

![Success across the six one-step comparisons. REI-VLA leads on both Qwen3-VL suites, SmolVLM2 LIBERO-Goal and PaliGemma LangGap](docs/assets/success.svg)

| Backbone | Trainable per method | LIBERO-Goal · REI / AE | LangGap · REI / AE |
|:--|--:|--:|--:|
| SmolVLM2-500M | 1,703,367 | **52%** / 40% | 27.5% / **52.9%** |
| Qwen3-VL-2B | 3,480,487 | **58%** / 32% | **60.8%** / 7.8% |
| PaliGemma-3B | 2,371,255 | 26% / **41%** | **64.7%** / 44.1% |

**The result depends on the backbone.** Without Qwen3-VL the totals are 172/404 vs 180/404. Both methods scored 0/150 on the novel test cohorts of a separate transfer experiment. No full CALVIN chain succeeded in the partial sweep. Starts repeat across models and Euler settings. These are exploratory measurements, with no independent retraining seeds.

[All 79 paired groups](results/summary.csv) · [Euler steps and latency](docs/results.md#quality-and-latency) · [Transfer](docs/results.md#transfer) · [Training curves](docs/results.md#training-and-validation) · [Earlier GPU runs](docs/results.md#earlier-gpu-campaign)

## What went wrong

In a separate cabinet experiment, the SmolVLM2 expert lifted the requested ramekin first in 22/25 episodes. REI-VLA did so in 8/25. Only one placement succeeded, by REI-VLA. Picking the correct object and finishing the task need separate measurements.

[![LangGap stove failure. The black bowl moves while the requested ramekin stays still](docs/assets/trajectory.png)](docs/assets/trajectory.mp4)

[Watch the 12-second telemetry replay](docs/assets/trajectory.mp4) · [Inspect the coordinates](results/trajectory.csv)

This **different** Qwen3-VL episode asked for a ramekin on the stove. The black bowl rose about 22 cm. The target stayed put. The video reconstructs recorded simulator positions.

## Quick start

Use Python 3.11–3.13 and the pinned Transformers version. The tests use random, small multimodal configurations on CPU and need no pretrained weights.

```bash
python -m pip install -r requirements.txt
python -m tests.check_models
python results/summarize.py
```

The text demo loads a pretrained model from the Hugging Face Hub on first use. Supply your own RGB observation.

```bash
python -m examples.plan frame.jpg "Place the light-colored bowl on the stove."
```

### Adapt a model

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from vla_rei0 import VLARei0
from examples.policy import action_prompt, plan, train_step, save_adapter, load_adapter

name = 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct'
processor = AutoProcessor.from_pretrained(name)
vlm = AutoModelForImageTextToText.from_pretrained(name, attn_implementation='sdpa')
policy = VLARei0(vlm, dict(r=8, alpha=8), state_dim=8, action_dim=7)
image = Image.open('frame.jpg').convert('RGB')
task = 'Place the light-colored bowl on the stove.'
inputs = action_prompt(policy, processor, image, task)
print(plan(policy, processor, image, task))
```

The other experiment IDs are `Qwen/Qwen3-VL-2B-Instruct` and `fal/paligemma-3b-mix-224`. Use a fresh full conditional-generation model per policy. The wrapper modifies its attention projections in place. Pass the inner VLM only for action-only use. For a new backbone check decoder access, projections, hidden width, image formatting, KV layout, mask support and position handling first.

### Train or load the adapter

```python
optimizer = torch.optim.AdamW(
    [p for p in policy.parameters() if p.requires_grad], lr=3e-4
)
# Each batch supplies model inputs and normalized demonstrations.
# state is [B, 8] or [B, K, 8]. actions is [B, 8, 7].
for inputs, state, actions in train_loader:
    loss = train_step(policy, optimizer, inputs, state, actions)
save_adapter(policy, 'adapter.pt')
```

`train_loader` is dataset-specific. Fit normalization statistics on the training split and keep the same units, state order, action convention, base revision, LoRA scale and processor settings at inference. The adapter file contains trainable tensors only.

```python
load_adapter(policy, 'adapter.pt')
policy.eval()
inputs = action_prompt(policy, processor, image, task)
chunk = policy.sample(normalized_state, inputs, H=8, steps=1)  # [B, 8, 7]
```

The output is normalized. Apply the training action scale and mean for offline evaluation. This research code contains no robot control loop.

### Compare equally sized policies

Here are three alternative constructors for SmolVLM2-500M. Choose one line per **fresh** VLM instance. For other widths and budgets see [parameter counts](docs/supplement.md#parameter-counts).

```python
from projected_ae import ProjectedAE
from alternating_reivla import ActionExpert, AlternatingReiVLA

budget = 1_703_367
policy = ProjectedAE(vlm, budget, width=80)
# policy = ActionExpert(vlm, ae_dim=80, attention_rank=8, budget=budget)
# policy = AlternatingReiVLA(vlm, pattern='LELE', ae_dim=80, attention_rank=8, budget=budget)
```

All support `velocity`, `sample` and `generate_text`. ProjectedAE takes one state and an 8 × 7 action chunk. Original expert-only weight files load into `policy.expert` with `load_adapter`. New files saved from the wrapper load into the wrapper.

### Ask the VLM for a plan

`policy.generate_text(inputs, max_new_tokens=48, do_sample=False)` accepts a processor-formatted **text** prompt and returns only new token IDs. [The example](examples/policy.py) uses the appropriate chat template or PaliGemma task format and decodes the answer. It asks for the target, a visible cue and the next subgoal.

The text call disables action LoRA by default, uses a fresh cache, and restores adapter flags, mode and Qwen rotary offsets even if generation fails. Use `use_lora=True` to test the adapted language path. Calls on one instance must be serialized. A plan is an optional language output. To condition actions on it, build a new action prompt and evaluate that format separately.

A real SmolVLM2-500M CPU check with the trained object-control adapter matched all 10 generated tokens of the frozen model on one prompt, then produced a finite 8 × 7 chunk. A separate planning request on that frame returned just “A bowl of food.” Preserving language generation does not establish reliable visual planning.

## Scope of this release

- The original `VLARei0` methods remain available. The release initializes both the LoRA output weight and bias to zero. Historical training zeroed only the weight. Loading trained tensors replaces both.
- The one-step, eight-action defaults match the headline comparison. Set `H=16, steps=8` for the longer sampling call from the original prototype.
- The action code targets Transformers 4.57.6 with SDPA on one device. An additional 5.19.0 test hit an incompatible cache indexing API. Use the pinned environment.
- [Tests](tests/check_models.py) cover masking, prefix reuse, native attention agreement, gradients and text restoration. [The supplement](docs/supplement.md) separates earlier prototypes and engineering timings from the trained policy comparisons.
