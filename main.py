import numpy as np

rng = np.random.default_rng(45)
matrix = rng.integers(0, 5 * 5 * 10, size=(5, 5))

print(matrix)