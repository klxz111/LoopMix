"""Robot:human = 4:6 batch mixer.

Deterministic quota sampler: every block of 10 samples contains exactly
4 robot + 6 human (shuffled within block by seed). This makes the ratio
exact per epoch segment rather than only in expectation, which matters
when comparing 12 architecture configs under identical data order.
"""
from __future__ import annotations

import random


class RatioMixer:
    def __init__(self, robot_items, human_items, robot_parts=4, human_parts=6, seed=42):
        assert robot_items and human_items
        self.robot = list(robot_items)
        self.human = list(human_items)
        self.rp, self.hp = robot_parts, human_parts
        self.seed = seed

    def stream(self, n_samples: int):
        """Yield (domain, item) with exact 4:6 ratio per block of 10."""
        rng = random.Random(self.seed)
        robot_pool, human_pool = [], []
        emitted = 0
        while emitted < n_samples:
            block = ["robot"] * self.rp + ["human"] * self.hp
            rng.shuffle(block)
            for domain in block:
                if emitted >= n_samples:
                    return
                if domain == "robot":
                    if not robot_pool:
                        robot_pool = self.robot[:]
                        rng.shuffle(robot_pool)
                    yield domain, robot_pool.pop()
                else:
                    if not human_pool:
                        human_pool = self.human[:]
                        rng.shuffle(human_pool)
                    yield domain, human_pool.pop()
                emitted += 1

    def batches(self, batch_size: int, n_batches: int):
        assert batch_size % (self.rp + self.hp) == 0, \
            "batch_size must be a multiple of 10 for exact 4:6 per batch"
        it = self.stream(batch_size * n_batches)
        for _ in range(n_batches):
            yield [next(it) for _ in range(batch_size)]
