"""Learning rate for a one-based AdamW update, including resumed runs."""
from math import cos, pi


def learning_rate(step, total_steps, warmup_steps, peak_lr, final_lr):
    if not 1 <= step <= total_steps or not 1 <= warmup_steps < total_steps:
        raise ValueError("Check the optimizer step and warmup length")
    if not 0 <= final_lr <= peak_lr or peak_lr <= 0:
        raise ValueError("Expected 0 <= final_lr <= peak_lr and peak_lr > 0")
    if step <= warmup_steps:
        return peak_lr * (step / warmup_steps)
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return final_lr + (peak_lr - final_lr) * (1 + cos(pi * progress)) / 2
