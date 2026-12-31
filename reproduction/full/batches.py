"""One-batch CPU lookahead in deterministic training order."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from full.data import sample
from full.schedule import order
from study import encode


def slice_inputs(inputs, start, stop):
    """Slice one-image-per-example batches, including Qwen's flattened patches."""
    n = len(inputs['input_ids'])
    if start == 0 and stop == n:
        return inputs
    batch = {name: tensor[start:stop] for name, tensor in inputs.items()}
    if 'image_grid_thw' in inputs:
        grid = inputs['image_grid_thw']
        patches = grid.prod(dim=1)
        if len(grid) != n or int(patches.sum()) != len(inputs['pixel_values']):
            raise ValueError('Expected one Qwen image grid per example and matching patches')
        first = int(patches[:start].sum())
        last = first + int(patches[start:stop].sum())
        batch['pixel_values'] = inputs['pixel_values'][first:last]
    return batch


def flow_draws(rng, shape):
    # The original trainer alternated Gaussian and beta draws in pairs. Keep that
    # stream, independently of how many examples run together on the GPU.
    noise = np.empty(shape, dtype=np.float32)
    times = np.empty(shape[0], dtype=np.float32)
    for begin in range(0, shape[0], 2):
        chunk = noise[begin : begin + 2]
        chunk[:] = rng.standard_normal(chunk.shape, dtype=np.float32)
        times[begin : begin + 2] = rng.beta(1, 1.5, len(chunk))
    return noise, times


class TrainingBatches:
    def __init__(self, data, config, policy, processor):
        self.data = data
        self.config = config
        self.policy = policy
        self.processor = processor
        self.size = sum(len(a['ix']) for a in data.values())
        self.epoch = None
        self.rows = []

    def prepare(self, step):
        c = self.config
        count = c['batch']
        rng = np.random.default_rng([c['seed'], step + 1])
        batch = []
        for index in range(step * count, (step + 1) * count):
            epoch, offset = divmod(index, self.size)
            if epoch != self.epoch:
                self.rows = order(self.data, c['dataset'], epoch, c['seed'])
                self.epoch = epoch
            domain, i = self.rows[offset]
            batch.append(sample(domain, self.data[domain], i, c, rng))
        images, prompts, states, actions = zip(*batch)
        inputs = encode(self.policy, self.processor, list(images), list(prompts), device='cpu')
        inputs = {k: v.pin_memory() for k, v in inputs.items()}
        actions = np.stack(actions).astype(np.float32, copy=False)
        eps, times = flow_draws(rng, actions.shape)
        arrays = (np.stack(states).astype(np.float32, copy=False), actions, eps, times)
        return inputs, tuple(torch.from_numpy(a).pin_memory() for a in arrays)

    def interval(self, start, end):
        if start >= end:
            return
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix='libero-input') as pool:
            future = pool.submit(self.prepare, start)
            for step in range(start, end):
                batch = future.result()
                if step + 1 < end:
                    future = pool.submit(self.prepare, step + 1)
                yield batch
