# Joint LIBERO repeat runs

Snapshot collected on 2026-12-29 UTC. The run ID combines backbone, variant and training seed. The backbone aliases smol, qwen and pali map to SmolVLM2, Qwen3-VL and PaliGemma. See [configs.json](configs.json) for exact revisions and schedules.

* [Training](training.csv) records sampled optimizer updates. Runs marked ffn are interrupted pre-dropout attempts and have no completed evaluation. They are separate from drop05.
* [Validation](validation.csv) contains 48 completed evaluations. Online loss is recorded separately from fixed train and validation FM probes. Each probe averages 200 demonstrations with four phases and four noise draws per phase. Historical probe fields retain the previous measurement for comparison.
* [Losses](losses.csv) contains 9,600 paired train and validation measurements. Episode indices are scoped to their suite and task.
* [Episodes](episodes.csv) contains 3,840 simulation outcomes. Its seed column is the rollout seed. Each suite column in validation.csv counts successes out of 20. Divide their sum by 80 for val_sr.
* [Selection](selection.csv) records the minimum validation FM and maximum validation SR independently for each run. The primary checkpoint is the minimum FM within that run. Compare step and SHA-256 before pairing SR with a checkpoint.
* [Seed 401 diagnostics](../libero-401/diagnosis.csv) show changes in loss by suite in the earlier series.

These are intermediate validation measurements. No test episodes enter selection. Training steps and learning rates differ between variants.

## Dropout implementation in the repeat trainer

The experiment used the following changes to the standalone training snapshot. This records the actual training path separately from the inference API. The same change was used on all three backbones. The frozen backbone stays in evaluation mode and only the six adapter dropout modules per decoder layer switch to training mode during updates.

```diff
--- a/vla_rei0.py
+++ b/vla_rei0.py
@@ -38,13 +38,14 @@
         self.scale = alpha / r
         self.layer = layer
         self.enabled = True
+        self.dropout = nn.Dropout(0.0)
         nn.init.kaiming_uniform_(self.A.weight, a=5**0.5)
         nn.init.zeros_(self.B.weight)
         nn.init.zeros_(self.B.bias)

     def forward(self, x):
         if self.enabled:
-            return self.layer(x) + self.scale * (self.B(self.A(x)))
+            return self.layer(x) + self.scale * (self.B(self.A(self.dropout(x))))
         else:
             return self.layer(x)
 class VLARei0(nn.Module):
@@ -129,7 +130,7 @@
         #return kv_cache

     def prefix(self, inputs):
-        if not self.cotrain:
+        if not self.cotrain and self.vlm.training:
             self.vlm.eval()

         #for layer in self.ffn_adapters:
--- a/train.py
+++ b/train.py
@@ -77,6 +77,11 @@
     size=sum(len(a['ix']) for a in data.values())
     assert size==229637 and c['batch']==8 and c['steps']==c['review_steps'][0]
     policy,proc=model(c)
+    from vla_rei0 import LoRAE
+    drops = [m.dropout for m in policy.decoder.modules() if isinstance(m, LoRAE)]
+    assert len(drops)==6*len(policy.decoder.layers)
+    for drop in drops:
+        drop.p = c.get("lora_dropout", 0.0)
     params={k:p for k,p in policy.named_parameters() if p.requires_grad}
     assert sum(p.numel() for p in params.values())==c['budget']
     settings=c['optimizer']
@@ -130,7 +135,17 @@
         assert step<=end
         for cpu_inputs, cpu_arrays in batches.interval(step, end):
             if paused():checkpoint();sys.exit(75)
+            if drops[0].p:
+                torch.cuda.manual_seed(c['seed'] * 1000000 + step)
+                for drop in drops:
+                    drop.train()
             total, microbatch = accumulate(policy, c['method'], cpu_inputs, cpu_arrays, opt, microbatch)
+            if drops[0].p:
+                if step == 0:
+                    assert all(drop.training for drop in drops)
+                    print('LoRA dropout active',len(drops),drops[0].p,flush=True)
+                for drop in drops:
+                    drop.eval()
             if not np.isfinite(total):
                 raise FloatingPointError(f'Non-finite training loss at {step+1}')
             if step==0:assert all(p.grad is not None for p in params.values())
```
