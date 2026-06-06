import numpy as np

class SeedManager:
    """
    Global seed manager: assign separate, reproducible random number generator to each entity.
    """
    def __init__(self, seed=42):
        self.master_seed = seed
        self.master_rng = np.random.default_rng(seed)

    def get_rng(self):

        child_seed = self.master_rng.integers(0, 2**32 - 1)

        return np.random.default_rng(child_seed)

    def __repr__(self):
        return f"SeedManager(master_seed={self.master_seed})"
