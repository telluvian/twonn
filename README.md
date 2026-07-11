# TwoNN Algorithm

An implementation of the TwoNN algorithm in numpy.

This estimates the underlying dimension of a provided data manifold. This is done through the difference between the nearest neighbour distance and the next nearest neighbour distance. 

## Implementation Details

This implementation is designed to process large datasets nearing total system RAM in scale.

For this reason, data is processed in chunks where possible to avoid hitting RAM limits. This will introduce small performance reductions for smaller datasets. If this is an issue, change the `chunk_size` variables to `float('int')`.

## Usage

Import the `two_nn_dimension` function and use as follows.

```python
from twonn import two_nn_dimension
intrinsic_dim = two_nn_dimension(data) # where data is a 2D array-like
print(f"Intrinsic dimension: {intrinsic_dim:.3f}")
```

Inspect the `./example.py` file for a more detailed overview.

```bash
uv run example.py
```

## Further Reading

For more information on the TwoNN algorithm and how it provides a reliable estimate for the underlying dimension of the data manifold, see the following resources.
* [Estimating the intrinsic dimension of datasets by a minimal neighborhood information](https://www.nature.com/articles/s41598-017-11873-y)
* [TwoNN Intrinsic Dimension Explained: Python and Visual Illustrations](https://data-processing.club/twonn/)
