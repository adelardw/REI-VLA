"""Verify the learning rate at every update and across AdamW restarts."""
import copy

import torch

from examples.schedule import learning_rate


def check_schedule():
    total = 225_511
    warmup = round(0.20 * total)
    peak, final = 2.5e-5, 2.5e-6
    rates = [learning_rate(i, total, warmup, peak, final) for i in range(1, total+1)]
    assert warmup == 45_102
    assert rates[0] == peak / warmup
    assert max(rates) == rates[warmup-1] == peak
    assert rates[-1] == final
    assert all(x < y for x, y in zip(rates[:warmup-1], rates[1:warmup]))
    assert all(x > y for x, y in zip(rates[warmup-1:], rates[warmup:]))
    print('first, 24576, peak, final', rates[0], rates[24575], max(rates), rates[-1])


def check_resume():
    def run(start, end, saved=None):
        x = torch.nn.Parameter(torch.tensor([0.3, -0.5], dtype=torch.float64))
        opt = torch.optim.AdamW([x], lr=0.)
        if saved is not None:
            x.detach().copy_(saved[0])
            opt.load_state_dict(saved[1])
        for step in range(start, end+1):
            opt.zero_grad(set_to_none=True)
            (x.square() * step).sum().backward()
            opt.param_groups[0]['lr'] = learning_rate(step, 40, 8, 2.5e-5, 2.5e-6)
            opt.step()
        return x.detach().clone(), copy.deepcopy(opt.state_dict())

    ref = run(1, 40)
    for stop in (1, 7, 8, 9, 21, 39):
        restored = run(stop+1, 40, run(1, stop))
        torch.testing.assert_close(restored, ref, rtol=0, atol=0)
    print('AdamW resume matches continuous training exactly')


if __name__ == '__main__':
    check_schedule()
    check_resume()
