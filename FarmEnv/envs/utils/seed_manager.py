import numpy as np

class SeedManager:
    """
    Global seed manager: assign separate, reproducible random number generator to each entity.
    """
    def __init__(self, base_seed=42):
        self.base_seed = base_seed
        self.counter = 0

    def get_rng(self):
        seed = self.base_seed + self.counter
        self.counter += 1
        return np.random.default_rng(seed)

    def __repr__(self):
        return f"SeedManager(base_seed={self.base_seed}, next_seed={self.base_seed + self.counter})"
