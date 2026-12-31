"""Portable replay of the two historical FFmpeg YUV420P-to-RGB conversions."""

from functools import lru_cache

import numpy as np


@lru_cache(maxsize=2)
def table(mode):
    with np.load(f'fixtures/rgb_{mode}.npz', allow_pickle=False) as lut:
        return lut['red'], lut['green'], lut['blue']


def rgb(planes, mode='train'):
    if planes.shape != (384, 256) or planes.dtype != np.uint8:
        raise ValueError('Expected 256 x 256 YUV420P')
    red, green, blue = table(mode)
    y = planes[:256]
    u, v = planes[256:].reshape(2, 128, 128).repeat(2, 1).repeat(2, 2)
    return np.stack((red[v, y], green[v, u, y], blue[u, y]), axis=-1)
