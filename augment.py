# Image degradation transforms for Experiment 3 (robustness).
# Kept in a top-level module so PyTorch DataLoader workers (spawn on macOS/Windows)
# can pickle and import these callables cleanly.

import hashlib
import io
import numpy as np
from PIL import Image


class JPEGCompress:
    def __init__(self, quality):
        self.quality = int(quality)

    def __call__(self, img):
        buf = io.BytesIO()
        img.save(buf, format='JPEG', quality=self.quality)
        buf.seek(0)
        return Image.open(buf).convert('RGB')


class ResizeDegrade:
    def __init__(self, scale):
        self.scale = float(scale)

    def __call__(self, img):
        w, h = img.size
        small = img.resize(
            (max(1, int(round(w * self.scale))), max(1, int(round(h * self.scale)))),
            resample=Image.Resampling.BILINEAR,
        )
        return small.resize((w, h), resample=Image.Resampling.BILINEAR)


class GaussianNoise:
    # Deterministic per-image seed so every model sees identical noisy images.
    def __init__(self, sigma, seed=0):
        self.sigma = float(sigma)
        self.seed = int(seed)

    def __call__(self, img):
        arr = np.asarray(img, dtype=np.float32)
        digest = hashlib.md5(arr[::16, ::16].tobytes()).digest()[:4]
        img_seed = int.from_bytes(digest, 'little') ^ self.seed
        rng = np.random.default_rng(img_seed)
        noisy = np.clip(arr + rng.normal(0.0, self.sigma, size=arr.shape), 0.0, 255.0)
        return Image.fromarray(noisy.astype(np.uint8), mode='RGB')


class CombinedDegrade:
    # Compound modification: downscale -> JPEG -> mild noise.
    def __init__(self, scale=0.5, quality=70, sigma=5.0, seed=0):
        self.resize = ResizeDegrade(scale)
        self.jpeg = JPEGCompress(quality)
        self.noise = GaussianNoise(sigma, seed=seed)

    def __call__(self, img):
        return self.noise(self.jpeg(self.resize(img)))
