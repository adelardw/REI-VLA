"""Prepare one observation prefix for repeated flow evaluations and Euler decoding."""

from functools import partial

import torch
from alternating_reivla import ActionExpert


def evaluation_precision(policy):
    device = policy.vel_head.weight.device.type
    enabled = device == 'cuda' or (device == 'cpu' and policy.vlm.dtype == torch.bfloat16)
    return torch.autocast(device, dtype=torch.bfloat16, enabled=enabled)


def velocity_field(policy, state, inputs, horizon):
    if state.ndim == 2:
        state = state[:, None]
    if isinstance(policy, ActionExpert):
        context = policy.prefix(inputs, state, horizon)
        return partial(policy.predict_velocity, context=context), context[1]

    # LELE reads the prefix without appending. The full ReiVLA decoder appends
    # suffix K/V in place, so restore the original prefix before every next call.
    cache = policy.prefix(inputs)
    pairs = tuple(cache)
    length = cache.get_seq_length()
    mask = policy.attention_mask(
        inputs['attention_mask'], state.shape[1], horizon, pairs[0][0].dtype
    )

    def velocity(noise, tau):
        try:
            return policy.predict_velocity(noise, state, tau, cache, mask)
        finally:
            if cache.get_seq_length() != length:
                cache.crop(length)

    return velocity, pairs


@torch.inference_mode()
def chunk(policy, state, inputs, steps=1):
    if steps < 1:
        raise ValueError('Euler steps must be positive')
    with evaluation_precision(policy):
        velocity, _ = velocity_field(policy, state, inputs, 8)
        # Draw on the observation device for every architecture. Equal rollout
        # seeds then give the same initial action noise even on CUDA.
        z = state.new_empty(
            (len(state), 8, policy.vel_head.out_features), dtype=torch.float32
        ).normal_()
        for step in range(steps):
            tau = z.new_full((len(state),), step / steps)
            z = z + velocity(z, tau) / steps
    return z
