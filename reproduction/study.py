"""One independent trial per CLI invocation. All weights must already be local."""

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

if not Path('trials.json').exists():
    raise RuntimeError('Run from the reproduction directory with the repository root on PYTHONPATH')
suites = {'libero-spatial': 220, 'libero-object': 280, 'libero-goal': 300, 'libero-10': 520}
names = {'Qwen3-VL-2B': 'qwen', 'SmolVLM2-500M': 'smol', 'PaliGemma-3B': 'pali'}
trials = json.loads(Path('trials.json').read_text())


def paused():
    return any(Path(p).exists() for p in ('PAUSE', 'YIELD', '../PAUSE', '../YIELD'))


def load(d):
    folder = Path('data') / d
    with np.load(folder / 'windows.npz', allow_pickle=False) as archive:
        a = dict(archive)
    if set(a['episode'][a['train']]) & set(a['episode'][~a['train']]):
        raise ValueError(f'Overlapping splits in {d}')
    a['frames'] = np.arange(len(a['train']))
    a['instruction'] = {i: [s] for i, s in enumerate(a['texts'])}
    for k in ('action', 'state'):
        a[k] = (a[k] - a[k + '_mean']) / a[k + '_std']
    a['pixels'] = np.load(folder / 'pixels.npy', mmap_mode='r')
    return a


def model(c):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import recipe

    torch.manual_seed(c['seed'])
    hub = Path(os.environ.get('MODEL_HUB', Path.home() / '.cache/huggingface/hub'))
    path = hub / ('models--' + c['model'].replace('/', '--')) / 'snapshots' / c['revision']
    vlm = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).to('cuda')
    proc = AutoProcessor.from_pretrained(path, local_files_only=True)
    proc.tokenizer.padding_side = 'left'
    if names[c['backbone']] == 'smol':
        proc.image_processor.do_image_splitting = False
        proc.image_processor.size = {'longest_edge': 512}
    return recipe.build(vlm, c).eval(), proc


def encode(policy, proc, images, texts, device='cuda'):
    from policy import inputs_for

    if policy.kind != 'qwen3_vl':
        return inputs_for(policy, proc, images, texts, device)
    return proc(
        images=[im.resize((224, 224), Image.Resampling.BILINEAR) for im in images],
        text=['<|vision_start|><|image_pad|><|vision_end|>' + t for t in texts],
        return_tensors='pt',
        padding='max_length',
        max_length=96,
    ).to(device)
