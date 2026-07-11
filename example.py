"""
Example test of the TwoNN algorithm on synthetic data.
"""

import numpy as np
from twonn import two_nn_dimension

def generate_swiss_roll(N: int = 1000, eps: float = 1e-3) -> np.ndarray:
    """
    Generating a classic swiss roll dataset
    Note that this has intrinsic dimension of 2 (as you can clearly see. you can also plot this dataset if you aren't certain)
    """
    noise = eps * np.random.uniform(size = N)
    tt = (3 * np.pi/2) * (1 + 2*np.random.uniform(size = N))
    height = 21 * np.random.uniform(size = N)
    x = (tt + noise) * np.cos(tt)
    y = height
    z = (tt + noise) * np.sin(tt)
    # coords = np.concatenate([x, y, z], axis=0)coords = np.stack([x, y, z], axis=1)
    coords = np.stack([x, y, z], axis=1)
    return coords

coords = generate_swiss_roll()

# run the below to plot this swiss roll, if you are curious about visualisation
# import matplotlib.pyplot as plt
# fig = plt.figure(figsize=(12,5))
# ax = fig.add_subplot(111, projection='3d')
# ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2])
# plt.show()

intrinsic_dim = two_nn_dimension(coords)
print(f"Found the intrinsic dimension: {intrinsic_dim:.3f}")
