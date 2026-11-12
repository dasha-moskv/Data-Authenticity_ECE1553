# Labels and data loaders for our GenImage subset.
#
# labels.csv is made once with make_labels() in Data/data_util.ipynb.
# Then in another notebook (e.g. in Src/):
#   import sys
#   sys.path.append('../Data')
#   from preprocess import get_dataloaders
#   loaders = get_dataloaders('../Data/Data_set', '../Data/labels.csv', task='binary')
#   for x, y in loaders['train']:
#     ...  # x is a (batch, 3, 224, 224) tensor, y is the label

import csv, random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

IMG_SIZE = 224
SPLITS = (0.8, 0.1, 0.1)  # train, val, test

# ImageNet mean and std, since we plan to fine-tune pretrained models
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_generators(data_root):
  return sorted([d.name for d in Path(data_root).iterdir() if d.is_dir()])


# ---------------- Labels ----------------

def make_labels(data_root, out_csv, seed=0):
  # Write one row per image: path, generator, is_ai, class_id, split
  # is_ai is 1 for AI and 0 for Real (binary task)
  # class_id is 0 for Real and 1..N for the generators in alphabetical order (multiclass task)
  # Paths are saved relative to data_root so the same csv works locally and on Colab
  data_root = Path(data_root)
  generators = get_generators(data_root)
  rng = random.Random(seed)
  rows = []
  for k, g in enumerate(generators):
    for folder, is_ai in [('AI', 1), ('Real', 0)]:
      files = sorted([f for f in (data_root / g / folder).iterdir() if f.is_file()])
      rng.shuffle(files)
      n_train = int(SPLITS[0] * len(files))
      n_val = int(SPLITS[1] * len(files))
      for i, f in enumerate(files):
        if i < n_train:
          split = 'train'
        elif i < n_train + n_val:
          split = 'val'
        else:
          split = 'test'
        class_id = k + 1 if is_ai == 1 else 0
        rows.append([f.relative_to(data_root).as_posix(), g, is_ai, class_id, split])

  with open(out_csv, 'w', newline='') as fh:
    writer = csv.writer(fh)
    writer.writerow(['path', 'generator', 'is_ai', 'class_id', 'split'])
    writer.writerows(rows)
  print('Wrote', len(rows), 'rows to', out_csv)
  return generators


def read_labels(csv_path):
  with open(csv_path, newline='') as fh:
    rows = list(csv.DictReader(fh))
  for r in rows:
    r['is_ai'] = int(r['is_ai'])
    r['class_id'] = int(r['class_id'])
  return rows


# ---------------- Dataset and loaders ----------------

def get_transform(train=False):
  # Image -> tensor. Resize the short side to IMG_SIZE, crop to IMG_SIZE x IMG_SIZE
  # (random crop and flip for training, center crop otherwise), then normalize.
  if train:
    crop = [transforms.RandomCrop(IMG_SIZE), transforms.RandomHorizontalFlip()]
  else:
    crop = [transforms.CenterCrop(IMG_SIZE)]
  return transforms.Compose(
    [transforms.Resize(IMG_SIZE)] + crop + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
  )


class GenImageDataset(Dataset):
  # task = 'binary' gives is_ai as the label, task = 'multiclass' gives class_id
  # degrade is an optional function (PIL image -> PIL image) for the robustness
  # experiment, e.g. blur or extra JPEG compression. It is applied before the transform.
  def __init__(self, data_root, rows, task='binary', train=False, degrade=None):
    self.data_root = Path(data_root)
    self.rows = rows
    self.task = task
    self.degrade = degrade
    self.transform = get_transform(train)

  def __len__(self):
    return len(self.rows)

  def __getitem__(self, i):
    r = self.rows[i]
    img = Image.open(self.data_root / r['path']).convert('RGB')  # some AI images are RGBA
    if self.degrade is not None:
      img = self.degrade(img)
    x = self.transform(img)
    if self.task == 'binary':
      y = r['is_ai']
    else:
      y = r['class_id']
    return x, y


def get_dataloaders(data_root, csv_path, task='binary', batch_size=64, num_workers=2,
                    exclude=None, degrade=None, seed=0):
  # Returns a dict with 'train', 'val' and 'test' DataLoaders.
  # exclude: list of generators to leave out of train and val (for the generalization
  #   experiment). The test set keeps every generator, so you can check the left-out one.
  # degrade: only applied to the test set (for the robustness experiment).
  rows = read_labels(csv_path)

  # For multiclass there are 8x more Real images than images of any one generator,
  # so we keep a random 1/N of the Real images to balance the classes
  if task == 'multiclass':
    rng = random.Random(seed)
    n_gen = len(set(r['generator'] for r in rows))
    rows = [r for r in rows if r['is_ai'] == 1 or rng.random() < 1 / n_gen]

  loaders = {}
  for split in ['train', 'val', 'test']:
    split_rows = [r for r in rows if r['split'] == split]
    if exclude is not None and split != 'test':
      split_rows = [r for r in split_rows if r['generator'] not in exclude]
    ds = GenImageDataset(data_root, split_rows, task,
                         train=(split == 'train'),
                         degrade=degrade if split == 'test' else None)
    loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == 'train'),
                                num_workers=num_workers)
    print(split, len(ds), 'images')
  return loaders
