"""Save the results of a few operations, to measure the size of the differences."""
import sys

import numpy as np

rng = np.random.default_rng(12345)
x = rng.uniform(-5.0, 5.0, 1_000_000)
p = rng.uniform(1e-6, 1.0, 1_000_000)
m = rng.uniform(0.0, 1.0, (300, 300))
np.savez(sys.argv[1], exp=np.exp(x), log=np.log(p), log1p=np.log1p(p), expm1=np.expm1(x),
         power=np.power(p, 0.3), dot=np.array([np.dot(p, x)]), matmul=(m @ m).ravel())
