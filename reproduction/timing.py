"""Reproduce the two Qwen action timing loops and the Reverse LoRA comparison."""

from collections import defaultdict
from statistics import median
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from inference import chunk
from language import first_action, qwen_inputs
from study import encode


def now():
    torch.cuda.synchronize()
    return perf_counter() * 1000


def timer(stamps):
    def mark(ids, scores):
        stamps.append(now())
        return scores

    return mark


@torch.inference_mode()
def benchmark(policy, processor):
    if policy.kind != 'qwen3_vl':
        raise ValueError('This protocol targets Qwen3-VL. See examples/benchmark.py for SmolVLM2.')
    with np.load('full/libero-joint-loss.npz', allow_pickle=False) as data:
        images, prompts, states = data['images'], data['prompts'], data['states']

    def observation(n):
        inputs = encode(policy, processor, [Image.fromarray(images[n])], [str(prompts[n])])
        state = torch.as_tensor(states[n : n + 1], dtype=torch.float32, device='cuda')
        return inputs, state

    timing = defaultdict(list)
    merged = policy.merged_for_inference()
    methods = [('lora', policy), ('merged', merged)]
    diff = []
    for i in range(24):
        n = 2 * (i % 10) + 1
        inputs, state = observation(n)
        outputs = []
        for j in (i % 2, 1 - i % 2):
            name, model = methods[j]
            torch.manual_seed(401 + n)
            start = now()
            outputs.append(chunk(model, state, inputs))
            elapsed = now() - start
            if i >= 4:
                timing[name + '_full'].append(elapsed)
        if i >= 4:
            diff.append((outputs[0] - outputs[1]).abs())
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(12):
            n = 2 * (i % 10) + 1
            inputs, state = observation(n)
            for j in (i % 2, 1 - i % 2):
                name, model = methods[j]
                torch.manual_seed(401 + n)
                start = now()
                prefix = model.prepare_prefix(inputs)
                prefetched = now()
                model.sample_from_prefix(state[:, None], prefix, H=8, steps=1)
                first = now()
                model.sample_from_prefix(state[:, None], prefix, H=8, steps=1)
                last = now()
                if i >= 2:
                    timing[name + '_prefill'].append(prefetched - start)
                    timing[name + '_reused'].append(last - first)
    reverse = policy.merged_for_inference(reverse_lora=True)
    sizes = {
        name: sum(p.numel() * p.element_size() for p in m.parameters()) / 2**30
        for name, m in [*methods, ('reverse', reverse)]
    }
    methods = [('original_text', merged), ('reverse', reverse)]
    validation = list(prompts[1::2])
    unique = list(dict.fromkeys(validation))
    scenes = [
        1 + 2 * validation.index(unique[i]) for i in np.linspace(0, len(unique) - 1, 10, dtype=int)
    ]
    with torch.autocast('cuda', dtype=torch.bfloat16):
        for i, n in enumerate(scenes[:2] + scenes):
            inputs, state = observation(n)
            outputs = []
            for j in (i % 2, 1 - i % 2):
                name, model = methods[j]
                torch.manual_seed(401 + n)
                start = now()
                outputs.append(chunk(model, state[:, None], inputs))
                elapsed = now() - start
                if i >= 2:
                    timing[name + '_action'].append(elapsed)
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        for q in range(2):
            for i, n in enumerate(scenes):
                question = (
                    'Describe the objects in this scene in one short sentence.'
                    if q
                    else first_action(prompts[n])
                )
                inputs = qwen_inputs(processor, [Image.fromarray(images[n])], [question]).to('cuda')
                for j in (i % 2, 1 - i % 2):
                    name, model = methods[j]
                    stamps = []

                    start = now()
                    model.generate_text(
                        inputs,
                        use_lora=False,
                        do_sample=False,
                        max_new_tokens=40,
                        logits_processor=[timer(stamps)],
                    )
                    now()
                    if i or q:
                        timing[name + '_first_token'].append(stamps[0] - start)
                        if len(stamps) > 1:
                            timing[name + '_next_token'].append(
                                (stamps[-1] - stamps[0]) / (len(stamps) - 1)
                            )
    return {
        'median_ms': {name: median(items) for name, items in timing.items()},
        'parameter_GiB': sizes,
        'mean_abs': float(torch.stack(diff).mean()),
        'max_abs': float(torch.stack(diff).max()),
        'calls_ms': timing,
    }
