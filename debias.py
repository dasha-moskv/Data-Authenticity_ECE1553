# On-the-fly removal of the GenImage format and size shortcuts.
#
# Why: in our GenImage subset every Real image is a JPEG of variable size and every
# AI image is a PNG of one fixed size per generator. The default pipeline in
# preprocess.py (decode -> Resize(224) -> crop) keeps both cues:
#   - JPEG block/quantization traces survive decoding, and only Real images have them.
#   - Resize(224) applies a fixed scale factor per generator (BigGAN x1.75, SD x0.44,
#     Midjourney x0.22, ...), which leaves a per-generator interpolation fingerprint.
# Notebook 03 shows the model uses these cues: JPEG on fakes -> "Real", blur on reals -> "AI".
#
# What this module does? (on-the-fly, in the DataLoader workers, so no new dataset is created)
#   1. Crop IMG_SIZE x IMG_SIZE at native resolution (no Resize), so no image is
#      resampled. Images smaller than IMG_SIZE (all BigGAN fakes, ~1-2% of reals)
#      are upscaled to IMG_SIZE first; this is the one remaining resampling path.
#   2. Training only: horizontal flip, and Gaussian blur with probability blur_prob.
#   3. Re-encode EVERY image (Real and AI) as JPEG: RANDOM quality in jpeg_train for
#      training, fixed quality jpeg_eval for val/test. Both classes now carry JPEG traces.
#   4. ToTensor + ImageNet normalization (same as before in preprocess.py).
#
# Known residual: Real images are compressed twice (original + step 3) and AI images
# once. Random training quality makes this hard to exploit; re-running Exp. 3 with this
# pipeline measures how much shortcut is left.
#
# Usage (drop-in for preprocess.get_dataloaders):
#   from debias import get_debiased_dataloaders
#   loaders = get_debiased_dataloaders('../Data/Data_set', '../Data/labels.csv', task='binary',
#                                      train_only=['stable_diffusion_v_1_4'])
#   # train_only=[...] trains/validates on those generators; test keeps all 8 (cross-generator).
#   # max_train_per_group=2000 caps each (generator, Real/AI) group in train to cut epoch time.
#
# IMPORTANT for the Src/ notebooks: their trial IDs hash only preprocess.py and train.py.
# When switching to this loader, also add debias.py to pipeline_hash and use a new
# OUTPUT_DIR (e.g. Results/classification_debiased), or old cached trials will be reused.

import io
import random
from pathlib import Path

from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

from preprocess import IMG_SIZE, MEAN, STD, read_labels


# ------ Per-image steps (top-level classes so DataLoader workers on Windows can pickle them) ------

class NativeCrop:
  # Crop size x size without resizing; random position for training, centre otherwise.
  def __init__(self, size=IMG_SIZE, train=False):
    self.size = size
    self.train = train

  def __call__(self, img):
    w, h = img.size
    if min(w, h) < self.size:
      # if too small to crop: upscale the short side to size (BigGAN 128px, a few reals)
      scale = self.size / min(w, h)
      img = img.resize((max(self.size, round(w * scale)), max(self.size, round(h * scale))), resample=Image.Resampling.BICUBIC)
      w, h = img.size
    if self.train:
      left = random.randint(0, w - self.size)
      top = random.randint(0, h - self.size)
    else:
      left = (w - self.size) // 2
      top = (h - self.size) // 2
    return img.crop((left, top, left + self.size, top + self.size))


class RandomBlur:
  # Gaussian blur with probability p, sigma drawn uniformly from sigma_range
  def __init__(self, p=0.5, sigma_range=(0.0, 3.0)):
    self.p = p
    self.sigma_range = sigma_range

  def __call__(self, img):
    if random.random() >= self.p:
      return img
    sigma = random.uniform(*self.sigma_range)
    if sigma <= 0:
      return img
    return img.filter(ImageFilter.GaussianBlur(radius=sigma))


class JPEGReencode:
  # Encode and decode as JPEG in memory. quality is an int (fixed) or a (low, high) range.
  def __init__(self, quality=95):
    self.quality = quality

  def __call__(self, img):
    if isinstance(self.quality, (tuple, list)):
      q = random.randint(int(self.quality[0]), int(self.quality[1]))
    else:
      q = int(self.quality)
    buf = io.BytesIO()
    img.save(buf, format='JPEG', quality=q)
    buf.seek(0)
    out = Image.open(buf)
    out.load()
    return out.convert('RGB')


def get_debiased_transform(train=False, jpeg_train=(65, 100), jpeg_eval=95, blur_prob=0.5, blur_sigma=(0.0, 3.0)):
  # PIL image -> normalized tensor, with the format and size cues removed
  steps = [NativeCrop(IMG_SIZE, train=train)]
  if train:
    steps += [transforms.RandomHorizontalFlip()]
    if blur_prob > 0:
      steps += [RandomBlur(blur_prob, blur_sigma)]
    steps += [JPEGReencode(jpeg_train)]
  else:
    steps += [JPEGReencode(jpeg_eval)]
  steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
  return transforms.Compose(steps)


# ------ Dataset and loaders ------

class DebiasedGenImageDataset(Dataset):
  # Same interface as preprocess.GenImageDataset (rows, task, degrade), different transform.
  # degrade (robustness experiment) is applied to the decoded image before the transform.
  def __init__(self, data_root, rows, task='binary', train=False, degrade=None, **transform_kwargs):
    self.data_root = Path(data_root)
    self.rows = rows
    self.task = task
    self.degrade = degrade
    self.transform = get_debiased_transform(train, **transform_kwargs)

  def __len__(self):
    return len(self.rows)

  def __getitem__(self, i):
    r = self.rows[i]
    img = Image.open(self.data_root / r['path']).convert('RGB')  # some AI images are RGBA
    if self.degrade is not None:
      img = self.degrade(img)
    x = self.transform(img)
    y = r['is_ai'] if self.task == 'binary' else r['class_id']
    return x, y


def cap_per_group(rows, max_per_group, seed=0):
  # Keep at most max_per_group rows for each (generator, is_ai) pair, chosen at random
  if max_per_group is None:
    return rows
  rng = random.Random(seed)
  groups = {}
  for r in rows:
    groups.setdefault((r['generator'], r['is_ai']), []).append(r)
  kept = []
  for key in sorted(groups):
    g = groups[key]
    kept += g if len(g) <= max_per_group else rng.sample(g, max_per_group)
  return kept


def get_debiased_dataloaders(data_root, csv_path, task='binary', batch_size=64, num_workers=2,
                             exclude=None, train_only=None, degrade=None, seed=0,
                             max_train_per_group=None, max_eval_per_group=None,
                             jpeg_train=(65, 100), jpeg_eval=95, blur_prob=0.5, blur_sigma=(0.0, 3.0)):
  # Returns a dict with 'train', 'val' and 'test' DataLoaders, like preprocess.get_dataloaders.
  # Uses the same split from labels.csv, so test images are identical across experiments.
  #   exclude:     generators to leave out of train and val (test keeps every generator)
  #   train_only:  the opposite: generators to KEEP in train and val, e.g. ['stable_diffusion_v_1_4']
  #                for the standard GenImage protocol (train on SD v1.4, test on all 8)
  #   degrade:     only applied to the test set (robustness experiment)
  #   max_train_per_group / max_eval_per_group: cap each (generator, Real/AI) group, to cut cost
  rows = read_labels(csv_path)
  generators = sorted(set(r['generator'] for r in rows))
  if train_only is not None:
    unknown = set(train_only) - set(generators)
    if unknown:
      raise ValueError(f'Unknown generators in train_only: {sorted(unknown)}')
    exclude = [g for g in generators if g not in train_only]

  # Same Real-image balancing as preprocess.py for the multiclass task
  if task == 'multiclass':
    rng = random.Random(seed)
    n_gen = len(generators)
    rows = [r for r in rows if r['is_ai'] == 1 or rng.random() < 1 / n_gen]

  transform_kwargs = dict(jpeg_train=jpeg_train, jpeg_eval=jpeg_eval, blur_prob=blur_prob, blur_sigma=blur_sigma)
  loaders = {}
  for split in ['train', 'val', 'test']:
    split_rows = [r for r in rows if r['split'] == split]
    if exclude is not None and split != 'test':
      split_rows = [r for r in split_rows if r['generator'] not in exclude]
    cap = max_train_per_group if split == 'train' else max_eval_per_group
    split_rows = cap_per_group(split_rows, cap, seed=seed)
    ds = DebiasedGenImageDataset(data_root, split_rows, task, train=(split == 'train'), degrade=degrade if split == 'test' else None, **transform_kwargs)
    loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == 'train'), num_workers=num_workers)
    print(split, len(ds), 'images')
  return loaders
