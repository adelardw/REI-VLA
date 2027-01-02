# Earlier inference measurements

See [isolated timings](../joint-libero/final/README.md#isolated-inference) for the final three-backbone comparison.

## Qwen3-VL

Qwen3-VL-2B with the seed 401 ReiVLA + FFN adapter at step 86,114. Measurements used BF16, batch size one and ten LIBERO validation scenes on an RTX 4090 shared with training. The two comparisons were separate runs. The [separate merged validation measurements](../joint-libero/merge-validation.csv) use later seeds and 80 starts per snapshot.

| Action path | Unmerged (ms) | Merged (ms) |
|---|---:|---:|
| Full action call | 135.65 | 89.86 |
| Prefill | 81.30 | 57.97 |
| Action call reusing an unchanged prefix | 53.65 | 31.31 |

The mean absolute action difference was 0.0071 and the maximum was 0.046875. Rounding the merged weights in BF16 can change the output.

| Measurement | Merge with original text projections | Merge with reverse LoRA |
|---|---:|---:|
| Parameter storage (GiB) | 6.374 | 4.057 |
| Action call (ms) | 88.90 | 88.99 |
| First text token (ms) | 56.37 | 75.10 |
| Subsequent token (ms) | 28.78 | 46.84 |

The unmerged policy used 4.056 GiB of parameter storage. These figures exclude caches, activations and peak allocation during the merge. Release references to the original policy and backbone to realize the memory saving.

The two merged policies gave identical actions on this check. Reverse LoRA approximates the original text projections after rounding. Greedy generations matched on 15 of 20 prompts and first tokens matched on 19 of 20. [Inspect the paired generations](reverse-lora.csv).

### What changed in the generated text?

On the ten first-action prompts, reverse LoRA preserved 9/10 full responses. It preserved 6/10 scene descriptions. This measures agreement with the original text path. Accuracy requires a separate target or a human rating.

In a [second comparison](action-text.json), enabling the action adapters on the text path produced different outputs from the original in all ten decoded strings. Merged and unmerged action adapters agreed with each other on 9/10. Both reached an end token in 7/10, compared with 10/10 for the original path. For example, when asked for the first action in the ketchup task, the original text path named ketchup. Both action-adapted paths named a green bottle. This ten-item probe used batches of two and a limit of 40 generated tokens. `*_first` is the first token ID and `*_end` indicates whether generation reached EOS.

[Recreate the prompts, outputs, memory and timings](../../reproduction/README.md#text-and-inference) · [Earlier noun and color probes on all three backbones](../../docs/archive/results.md#action-lora-during-text-generation)
