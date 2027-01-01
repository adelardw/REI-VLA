# REI-VLA and Action Expert on Joint LIBERO

[Per-run losses and test scores](../followup/README.md) · [Scene changes and inference](../final/README.md) · [Offline comparison](compare.html) · [Analysis in Russian](evidence.md)

Download `compare.html` and open it locally to switch among the four checkpoint rules. The standalone chart contains all nine pairs and requires no network connection. In the numeric records, `dense` is the time-conditioned Action Expert and `lora` is REI-VLA with rank 24 on both attention and FFN projections.

## What changes the result?

At 114,819 updates REI-VLA led by 5.14 percentage points. At each run’s minimum validation flow matching loss, Action Expert led by 5.64 points. Capping the search for that same minimum at 114,819 updates reduced the difference to 0.88 points in favor of REI-VLA, with a paired 95% task interval of −2.67 to +4.39. The data support either direction under this last rule.

The primary comparison selected each run’s own minimum validation loss. We computed the other three comparisons retrospectively. All use the same 18 training runs. Repeated selections of the same checkpoint reuse the same 2,000 outcomes. The 34 distinct policies evaluated across these rules account for 68,000 test episodes.

| Question | Records |
|---|---|
| Which checkpoint did each rule select? | [Loss minima and fixed step](checkpoint_audit.csv), [highest validation success in four epochs](../final/best_val_sr.csv) |
| What happened for each backbone and seed? | [Three rules by pair](pairs_by_rule.csv), [fourth rule by pair](../final/val_sr_pairs.csv), [suite breakdown](suite_effects.csv) |
| How much did the difference change? | [Paired contrasts](paired_contrasts.csv), [change by subset](change_in_gap.csv), [sensitivity to seed 401](selection_sensitivity.csv) |
| How did training and validation diverge? | [Twelve shared checkpoints](common_history.csv), [individual pairs](fixed_pair_audit.csv), [validation split sensitivity](split_half.csv) |
| Can both instructions succeed from the same first frame? | [Paired commands](two_commands.csv) |
| Does merging preserve greedy text tokens? | [Token agreement on 60 prompts](isolated_text.csv) |

Intervals use 50,000 draws of ten tasks with replacement within each of the four suites. Both policies and all seeds share each task draw. The intervals condition on the trained checkpoints. Seed 401 used no LoRA dropout. Seeds 503 and 607 used 5%. Differences in learning rate, warmup and parameter count also limit architectural conclusions.

## Training records and checkpoint index

The [numeric training log](online_train.csv.gz) preserves 221,307 rows in file order within each of 24 runs. [Training summary](training_summary.csv) lists the last logged and last validated updates separately. The 18 runs used above are listed in the [main history](../followup/history.csv). Six additional runs belong to the historical export and do not enter any of the four comparisons.

- Each `loss` is the instantaneous training loss at a logged update, usually every 25 steps. The `online_train_fm` column in the checkpoint history averages all examples since the previous check. The separate `train_fm` and `val_fm` columns use fixed evaluation samples.
- The scanner preserves repeated steps. The `segment` counter increases when the step goes backwards. This happened once each for Action Expert seed 401 on SmolVLM2 and Qwen3-VL. Elapsed time and peak reserved GPU memory belong to the logging process. A process restart can reset them.
- [Adapter index](adapters.csv) lists one SHA-256 per selected file. Filter `roles` by `final_test` for the 34 primary comparison files. The archive also identifies 12 additional tested snapshots and 23 validation peaks without a test score in these exports. Empty test fields mean no result here. No score was imputed.
- The repository contains measurements and checksums. The adapter binaries are stored separately. Compare the SHA-256 of an original checkpoint with the index before replay. A fresh training run can produce different weights.

## Reproduce the analysis

From the repository root with Python 3.11 and NumPy, run

```bash
bash reproduction/run.sh verify
bash reproduction/run.sh followup
bash reproduction/run.sh final_checks
bash reproduction/run.sh publication
```

The last command rebuilds the tables and offline chart. It checks all 383 distinct validation checkpoints against the numeric logs by training key, update and learning rate. It checks the selected digests and scores against the underlying exports. The [training guide](../../../reproduction/README.md) covers rerunning the simulator.

## Research notes

[Interpretation and possible venues](notes.md) and [three AI-assisted reviews](reviews.md) record internal discussions based on the results at commit `b1d77d5`. These pre-submission notes carry no editorial or conference decision.
