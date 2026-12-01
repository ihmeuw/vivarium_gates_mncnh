"""Minimal reproducible example: the same numpy code on the same inputs, on two kinds of node.

Usage: python probe.py
Prints one line per operation: a SHA-256 of the result's bytes. Equal hashes mean
bit-identical results.
"""
import hashlib
import os
import platform
import subprocess

import numpy as np


def digest(array) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


rng = np.random.default_rng(12345)
x = rng.uniform(-5.0, 5.0, 1_000_000)
p = rng.uniform(1e-6, 1.0, 1_000_000)
m = rng.uniform(0.0, 1.0, (300, 300))

flags = subprocess.run(["grep", "-m1", "flags", "/proc/cpuinfo"], capture_output=True, text=True).stdout
model = subprocess.run(["grep", "-m1", "model name", "/proc/cpuinfo"], capture_output=True, text=True).stdout
print("host", platform.node())
print("cpu", model.split(":", 1)[-1].strip())
print("avx2", " avx2 " in flags, "avx512f", " avx512f " in flags)
print("numpy", np.__version__, "NPY_DISABLE_CPU_FEATURES", os.environ.get("NPY_DISABLE_CPU_FEATURES", ""))
print("input        ", digest(x), digest(p), digest(m))
results = {
    "exp(x)": np.exp(x),
    "log(p)": np.log(p),
    "log1p(p)": np.log1p(p),
    "expm1(x)": np.expm1(x),
    "power(p, 0.3)": np.power(p, 0.3),
    "sqrt(p)": np.sqrt(p),
    "p * x + x": p * x + x,
    "1 - exp(-p)": 1.0 - np.exp(-p),
    "sum(p)": np.array(np.sum(p)),
    "cumsum(p)": np.cumsum(p),
    "dot(p, x)": np.array(np.dot(p, x)),
    "m @ m": m @ m,
    "sum(exp(x))": np.array(np.sum(np.exp(x))),
}
for name, value in results.items():
    print(f"{name:14}", digest(value))
