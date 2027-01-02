# Data dictionary

Before publication, reproducing the experiments is permitted. Reusing protected materials to improve results requires written permission. From publication, non-commercial improvements are allowed under the [results terms](../RESULTS-LICENSE.md) and [code license](../LICENSE).

[Results and protocols](../docs/results.md) · [Four checkpoint rules](joint-libero/publication/README.md) · [Back to REI-VLA](../README.md)

For the [Joint LIBERO comparison](joint-libero/publication/README.md), use `bash reproduction/run.sh verify` to check the original paired losses and rollouts. See the [reproduction guide](../reproduction/README.md) for a new training or evaluation run.

For the historical pilots, run `python results/summarize.py` from the repository root to regenerate [summary.csv](summary.csv) with Python's standard library. The export contains numerical observations and task identifiers. It excludes model weights, training samples, raw camera frames and machine logs.

## Historical exports

The [pilot results](../docs/archive/results.md), [supplement](../docs/archive/supplement.md) and [rank-8 study](../docs/archive/libero-r8.md) used earlier policies. The files below describe those studies. The [final comparison](joint-libero/publication/README.md) uses its own tables.

### Paired evaluations

[Pairs](pairs.csv) contains **3,653 comparisons**, split into 2,543 in the Euler sweep, 750 in the transfer study and 360 in the object-control study including validation. Starts repeat across several groups. A comparison is two rollouts. Aggregate only within the intended cohort.

| Field | Meaning |
|:--|:--|
| suite | `sweep`, `transfer` or `control` |
| dataset | Training suite or controlled pilot. Novel LIBERO transfer uses LIBERO-Object. |
| model | Backbone family |
| split | Original study, familiar or new validation/test, or held-out CALVIN |
| euler | Number of velocity evaluations per chunk |
| checkpoint | Controlled pilot update or `selected` for independent per-arm selection |
| task, start | Task key and simulator start ID, or `chain` and CALVIN sequence ID |
| rei_, ae_ | REI-VLA and ProjectedAE respectively |
| success | 0 or 1 for the complete task, including all five commands in CALVIN |
| length | Completed CALVIN chain length |
| first_lift | Correct first lift in the object-control study |
| chunk_ms | Space-separated per-chunk milliseconds, rounded to five decimals |

In [summary.csv](summary.csv), `n` counts pairs and `wins` counts successful episodes, including successes shared by both methods. `pct` is success percentage. `delta_pp` uses the unrounded difference. `ms` is the median across all chunks in the group. `length` is a mean and `first_lift` a count. The four joint outcomes partition the group. An empty field indicates a quantity outside the protocol or unavailable. Zero denotes an observed value.

## Other exports

| File | Contents |
|:--|:--|
| [gpu.csv](gpu.csv) | Earlier paired GPU runs with checkpoint steps and CALVIN command completion fractions |
| [control-training.csv](control-training.csv) | Logged losses, seconds per update and validation points. Validation occupies its own rows. |
| [validation.csv](validation.csv) | Checkpoint curves for the earlier training runs. Resumed parts overlap. |
| [grounding.csv](grounding.csv) | Text probes, expected labels, exact choice scores and token counts where logged. Open answers have no correctness label. |
| [light-bowl.json](light-bowl.json) | Noun versus color probes and observed object motion |
| [parallel.csv](parallel.csv) | Three two-worker trials per tested model |
| [trajectory.csv](trajectory.csv) | 3D positions in metres, including the initial state, for the [stove replay](../docs/assets/trajectory.mp4) |
| [traces.json](traces.json) | Contact, distance, grasp and lift diagnostics on twelve replays |
| [warmup.json](warmup.json) | Separate fixed-observation latency samples, excluded from rollout medians |
| [probes.json](probes.json) | 141 historical engineering records, including FAST, direct, expert, cache, precision and depth variants |
| [pilot-metrics.json](pilot-metrics.json) | Numeric metrics from 43 training, ablation and preflight reports. Some test records overlap the GPU summary. |
| [so101.json](so101.json) | SO-101 pick-and-place offline losses and test errors |
| [smolvla.json](smolvla.json) | SmolVLA action-loop equivalence and gradient check |
| [chartqa.json](chartqa.json) | Earlier ChartQA validation and test experiment |

The supplementary JSON exports retain the original experiment identifiers and available numerical fields. Some historical modes refer to prototypes outside this code release. A parameter count, forward shape or timing alone is not a trained policy result.

## Archived revisions

| Model or split | Revision recorded with the checkpoints |
|:--|:--|
| HuggingFaceTB/SmolVLM2-500M-Video-Instruct | `4cde9d208e19519c36917aa170fffc7e381aa0ad` |
| Qwen/Qwen3-VL-2B-Instruct | `89644892e4d85e24eaac8bacfd4f463576704203` |
| fal/paligemma-3b-mix-224 | `d1d8734c9c3ad0ccfeea4afc270faa356c2ba515` |
| LIBERO-Goal | `e5907374380b8f96511957e6ba5582be52a1e179` |
| LangGap | `5283f87d62450ab9a2479241845cd41ab698958d` |
| CALVIN ABC → D | `d9b717b77d8206895939034ee3935dd8337cafdd` |
