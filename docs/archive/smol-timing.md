# SmolVLM2-500M on a shared RTX 4090

[Full measurements](../../results/inference/smol.csv) · [Final measurements](../../README.md#action-latency) · [Code](../../examples/benchmark.py)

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
