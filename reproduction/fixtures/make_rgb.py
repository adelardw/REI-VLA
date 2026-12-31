"""Make one conversion table from synthetic 256x256 YUV420P frames.
Run on the original platform, x86-64 for training or arm64 for the old probe.
"""

import sys

import av
import numpy as np


def make():
    # The chroma of each pair of rows is constant. Columns cover all luma codes.
    plane = np.empty((384, 256), dtype=np.uint8)
    plane[:256] = np.arange(256, dtype=np.uint8)
    u = plane[256:320].reshape(128, 128)
    v = plane[320:].reshape(128, 128)
    red = np.empty((256, 256), dtype=np.uint8)
    green = np.empty((256, 256, 256), dtype=np.uint8)
    blue = np.empty_like(red)
    for start in (0, 128):
        u[:] = np.arange(start, start + 128)[:, None]
        for j in range(256):
            v.fill(j)
            im = av.VideoFrame.from_ndarray(plane, format='yuv420p').to_ndarray(format='rgb24')
            assert np.array_equal(im[0::2], im[1::2])
            red[j] = im[0, :, 0]
            green[j, start : start + 128] = im[::2, :, 1]
            blue[start : start + 128] = im[::2, :, 2]
    return {'red': red, 'green': green, 'blue': blue}


if __name__ == '__main__':
    np.savez_compressed(sys.argv[1] if len(sys.argv) > 1 else sys.stdout.buffer, **make())
