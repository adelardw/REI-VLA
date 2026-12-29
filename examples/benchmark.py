"""Time full action calls on SmolVLM2 using three trained LIBERO checkpoints."""
import argparse
import csv
from time import perf_counter

import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from alternating_reivla import DenseAE, AlternatingReiVLA
from examples.policy import prepare_inputs, load_adapter
from vla_rei0 import VLARei0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'data', 'dense', 'lele', 'rei', 'output'):
        parser.add_argument('--' + name, required=True)
    args = parser.parse_args()
    torch.manual_seed(401)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    policies = {}
    for name in ('dense', 'lele', 'rei'):
        vlm = AutoModelForImageTextToText.from_pretrained(
            args.model, local_files_only=True, dtype=torch.bfloat16,
            attn_implementation='sdpa').to('cuda')
        if name == 'dense':
            policy = DenseAE(vlm)
        elif name == 'lele':
            policy = AlternatingReiVLA.from_vlm(vlm, dict(r=64, alpha=64),
                                                ae_dim=80, attention_rank=64, budget=9761655)
        else:
            policy = VLARei0.from_vlm(vlm, dict(r=24, alpha=24))
        print(name, flush=True)
        load_adapter(policy, getattr(args, name))
        policies[name] = policy.eval()
    policies['merged'] = policy.merged_for_inference(reverse_lora=True)
    with np.load(args.data, allow_pickle=False) as data:
        images, prompts, states = data['images'], data['prompts'], data['states']
    cases = []
    for i in range(1, 21, 2):
        inputs = prepare_inputs(policy, processor, Image.fromarray(images[i]), str(prompts[i]))
        state = torch.as_tensor(states[i:i+1], dtype=torch.float32, device='cuda').reshape(1, 1, 8)
        cases.append((inputs, state))
    order = list(policies)
    with open(args.output, 'w', newline='') as stream, torch.inference_mode(), torch.autocast('cuda', torch.bfloat16):
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['round', 'scene', 'method', 'ms'])
        for i in range(44):
            inputs, state = cases[i % len(cases)]
            for name in order:
                torch.cuda.synchronize()
                start = perf_counter()
                actions = policies[name].sample(state, inputs, H=8, steps=1)
                torch.cuda.synchronize()
                elapsed = 1000 * (perf_counter() - start)
                assert actions.shape == (1, 8, 7) and torch.isfinite(actions).all()
                if i >= 4:
                    writer.writerow([i - 4, i % len(cases), name, round(elapsed, 4)])
            order = order[1:] + order[:1]


if __name__ == '__main__':
    main()
