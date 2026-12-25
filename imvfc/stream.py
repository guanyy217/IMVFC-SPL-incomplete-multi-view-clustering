"""Reproduce the seed-0 CUDA sampling schedule for small, double-precision starts on CPU.

Each draw in this example consumes one Philox4x32-10 block per active
subsequence. A single weighted draw is an exponential race over rows.
The stream does not depend on the dataset, labels or any saved partition.
"""

import numpy as np
import torch


class KMeansStream:
    def __init__(self, seed):
        self.seed = int(seed)
        self.block = 0

    def words(self, n):
        lo = 0xFFFFFFFF
        a = np.full(n, self.block, dtype=np.uint64)
        b = np.zeros_like(a)
        c = np.arange(n, dtype=np.uint64)
        d = np.zeros_like(a)
        k, l = self.seed & lo, self.seed >> 32
        for _ in range(10):
            x = a * 0xD2511F53
            z = c * 0xCD9E8D57
            a, b = (z >> 32) ^ b ^ k, z & lo
            c, d = (x >> 32) ^ d ^ l, x & lo
            k = (k + 0x9E3779B9) & lo
            l = (l + 0xBB67AE85) & lo
        self.block += 1
        return a, b

    def index(self, n):
        return int(self.words(1)[0][0]) % n

    def sample(self, probabilities):
        a, b = self.words(len(probabilities))
        u = ((a ^ (b << 21)).astype(np.float64) + 0.5) * (2.0**-53)
        noise = np.maximum(-np.log(u), 2.0**-53)
        return int(torch.argmax(probabilities / torch.from_numpy(noise)))
