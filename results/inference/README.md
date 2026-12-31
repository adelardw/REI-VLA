# Inference measurements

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

[Recreate the prompts, outputs, memory and timings](../../reproduction/README.md#text-and-inference) · [Earlier noun and color probes on all three backbones](../../docs/results.md#action-lora-during-text-generation)

## SmolVLM2-500M

[Full measurements](smol.csv) · [Summary](../../README.md#action-latency) · [Code](../../examples/benchmark.py)

Run from the root with a local SmolVLM2 checkpoint, the LIBERO probe archive (images, prompts, states), and three trained adapter files.

```bash
python -m examples.benchmark --model "$MODEL" --data "$DATA" --dense "$DENSE" --lele "$LELE" --rei "$REI" --output speed.csv
```

The [data preparation command](../../reproduction/README.md#3-rebuild-the-inputs) creates `reproduction/full/libero-joint-loss.npz` for `DATA`. Use the pinned SmolVLM2 snapshot directory for `MODEL` and compatible local adapter files for the other three paths. The original timing weights below are separate from the test selections. The repository excludes adapter binaries. Freshly trained weights allow repeating the protocol with new checkpoints.

The benchmark uses a shared RTX 4090, PyTorch SDPA, BF16 autocast and synchronized wall time. It discards four calls per policy and rotates call order across the next 40 rounds. Each round uses the same scene for all policies. The first input is a preprocessed image and instruction plus one robot state. Each call rebuilds the prefix and produces eight actions with one Euler step. Different policies draw their own noise. No task success is inferred from this measurement.

The trained checkpoints differ in training seed, rank and parameter count. Only the two REI-VLA paths use identical weights before merging. The Dense AE checkpoint uses adaptive RMS normalization. LELE uses rank 64. REI-VLA uses rank 24 for QKV and FFN with training dropout disabled during evaluation.

| Method | Training seed | Adapter SHA-256 |
|---|---:|---|
| dense | 503 | `63290eb3f040ce0ea1bdf956545b409538f5d801c5ce0d14fbf60c47b63e9a3f` |
| lele | 401 | `a7f26ca17bbdbb698b82fb53442d8664ff0f744bf852130175582bedede535ba` |
| rei and merged | 503 | `f1038acccd083f3c7ff36f8466a3631d66e2aedaf5d30ce78ba741dcb85f58a3` |
