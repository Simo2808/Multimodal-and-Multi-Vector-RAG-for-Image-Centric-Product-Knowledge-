"""A deterministic stand-in for the sentence-transformers model, for tests without a GPU."""
import hashlib

import numpy as np
from PIL import Image


class FakeModel:
    dim = 8

    def __init__(self):
        self.calls = []  # (n inputs, batch_size, prompt)

    def _vec(self, x, prompt):
        key = x.tobytes() if isinstance(x, Image.Image) else str(x).encode()
        key += b"|" + str(prompt).encode() + (str(x.size).encode() if isinstance(x, Image.Image) else b"")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:4], "little")
        v = np.random.default_rng(seed).normal(size=self.dim)
        return v

    def encode(self, inputs, batch_size=32, normalize_embeddings=False, convert_to_numpy=True, prompt=None):
        self.calls.append((len(inputs), batch_size, prompt))
        v = np.stack([self._vec(x, prompt) for x in inputs]).astype("float64")
        if normalize_embeddings:
            v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v
