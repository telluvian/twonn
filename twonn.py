"""
Implementation of the TwoNN dimensionality estimation algorithm.

RAM-aware, such that many operations are chunked to keep memory usage limited.
"""

import numpy as np
from tqdm.auto import tqdm

def two_nn_dimension(data, tqdm_bar=True, chunk_size: int = 2000) -> float:
    """
    Calculate the effective dimension of the data using the TwoNN algorithm.
    
    ----------------------
    Parameters:
    
    data: 2d array-like
        2d data matrix. Rows are data points, columns are features.

    tqdm_bar: bool (default=True)
        Whether to provide a progress bar for the nearest neighbours calculation, by far the slowest part of the calculation.
    
    chunk_size: int
        Number of data points in the input array to compute the nearest neighbours for in a single pass. Increasing this increases peak RAM allocation.

    ----------------------
    Returns:
    
    m: float
        Intrinsic dimension of the input data according to the TwoNN algorithm.
    """
    # get the nearest neighbours of each point in the dataset
    # |x-y|^2 = x^2 + y^2 - 2x.y ; x.y = |x||y|cos(theta)
    X = np.array(data)
    n = X.shape[0]

    sq = np.einsum("ij,ij->i", X, X) # dot product of each row with itself # (n,)

    # preallocating distance arrs
    r1 = np.empty(n, dtype=np.float32) # nearest neighbour distance
    r2 = np.empty(n, dtype=np.float32) # next nearest neighbour distance

    chunk_idxs = range(0, n, chunk_size)
    if tqdm_bar:
        pbar = tqdm(chunk_idxs, desc="Calculating nearest neighbours", dynamic_ncols=True, leave=False)
    else:
        pbar = chunk_idxs # same underlying iterable
    for start in pbar:
        end = min(start + chunk_size, n)
        chunk = X[start:end]                     # (c, d)
        # (c, n) distance block -- NOT (n, n)
        d_block = sq[start:end, None] + sq[None, :] - 2.0 * (chunk @ X.T)
        np.maximum(d_block, 0, out=d_block)       # clip float32 before sqrt to avoid rounding noise causing exception
        rows_local = np.arange(end - start)
        d_block[rows_local, start + rows_local] = np.inf  # mask self-distance

        part = np.argpartition(d_block, 1, axis=1)[:, :2]         # (c, 2) -- cheap operation
        part_vals = np.take_along_axis(d_block, part, axis=1)      # (c, 2)
        order = np.argsort(part_vals, axis=1)
        sorted_vals = np.take_along_axis(part_vals, order, axis=1)

        r1[start:end] = np.sqrt(sorted_vals[:, 0])
        r2[start:end] = np.sqrt(sorted_vals[:, 1])

        del d_block, part, part_vals  # explicit, helps peak RSS on some allocators

    # removing r1 values of 0 caused by duplicate points
    valid = r1 > 0
    n = sum(valid == 1) # redefining n to be the number of valid point
    mu = np.divide(r2[valid], r1[valid])
    mu.sort() # sorting in-place

    ln_mu = np.log(mu) # element-wise log
    k = np.arange(n) # number of data points
    y_coord = -np.log1p(-k/n)

    # least squares fit with bias forced to zero
    m = np.sum(ln_mu * y_coord) / np.sum(np.pow(ln_mu, 2)) 

    return m
