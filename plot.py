# Plotting functions shared by the notebooks in Src/ and Models/.
#
# To use it from a notebook in Src/ or Models/:
#   import sys
#   sys.path.append('..')
#   from plot import plot_history, plot_accuracy_by_generator, plot_confusion_matrix, show_images
#
# They work with what train.py returns:
#   model, history = train(...)
#   results = accuracy_by_generator(model, loader, device)
#   preds, labels = predict(model, loader, device)

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Colors for the train and val curves (wow I did not know vscode would color the hex codes in the editor!)
TRAIN_COLOR = '#2a78d6'
VAL_COLOR = '#eb6834'

# ImageNet mean and std, keep it same as in preprocess.py, to undo the normalization in show_images
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def finish_plot(fig, save_path=None):
  if save_path is not None:
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=160, bbox_inches='tight')
  plt.show()
  return fig if save_path is not None else None


def plot_history(history, title=None, save_path=None, best_epoch=None):
  # Loss and accuracy per epoch, for train and val, side by side.
  # Pass the selected epoch when early stopping uses a minimum improvement threshold.
  epochs = np.arange(1, len(history['train_loss']) + 1)
  if best_epoch is None:
    best_epoch = epochs[np.argmin(history['val_loss'])]

  fig, axes = plt.subplots(1, 2, figsize=(11, 4))
  for ax, metric in zip(axes, ['loss', 'acc']):
    ax.plot(epochs, history['train_' + metric], color=TRAIN_COLOR, linewidth=2, marker='o', label='train')
    ax.plot(epochs, history['val_' + metric], color=VAL_COLOR, linewidth=2, marker='o', label='val')
    ax.axvline(best_epoch, color='gray', linestyle='--', linewidth=1, label='best epoch')
    ax.set_xlabel('epoch')
    ax.set_ylabel('loss' if metric == 'loss' else 'accuracy')
    ax.set_xticks(epochs)
    ax.grid(alpha=0.3)
    ax.legend()
    
  axes[0].set_title('Loss')
  axes[1].set_title('Accuracy')
  if title is not None:
    fig.suptitle(title)
  plt.tight_layout()
  return finish_plot(fig, save_path)


def plot_accuracy_by_generator(results, title='Accuracy by generator', save_path=None):
  # Horizontal bar per generator, from the dict that accuracy_by_generator() returns.
  # The dashed line at 0.5 is what you get by guessing on the binary task.
  names = list(results.keys())
  accs = list(results.values())

  fig, ax = plt.subplots(figsize=(7, 0.5 * len(names) + 1))
  bars = ax.barh(names, accs, color=TRAIN_COLOR, height=0.6)
  ax.bar_label(bars, labels=[f'{a:.3f}' for a in accs], padding=3, fontsize=9)
  ax.axvline(0.5, color='gray', linestyle='--', linewidth=1)
  ax.set_xlim(0, 1.08)  # a bit of room for the labels
  ax.invert_yaxis()      # first generator at the top
  ax.set_xlabel('accuracy')
  ax.set_title(title)
  ax.grid(axis='x', alpha=0.3)
  plt.tight_layout()
  return finish_plot(fig, save_path)


def plot_confusion_matrix(preds, labels, class_names, normalize=True, title='Confusion matrix', save_path=None):
  # Rows are the true class, columns are the predicted class.
  # With normalize=True each row adds up to 1, so the diagonal is the accuracy for that class.
  preds = np.asarray(preds)
  labels = np.asarray(labels)
  n = len(class_names)

  # Count how often each true class got each predicted class
  cm = np.zeros((n, n))
  for t, p in zip(labels, preds):
    cm[t, p] += 1
  if normalize:
    cm = cm / cm.sum(axis=1, keepdims=True)

  fig, ax = plt.subplots(figsize=(0.7 * n + 3, 0.7 * n + 2.5))
  im = ax.imshow(cm, cmap='Blues', vmin=0)
  fig.colorbar(im, ax=ax, fraction=0.046)

  # Write the number in each cell, white on dark cells so it stays readable
  for i in range(n):
    for j in range(n):
      text = f'{cm[i, j]:.2f}' if normalize else str(int(cm[i, j]))
      color = 'white' if cm[i, j] > cm.max() / 2 else 'black'
      ax.text(j, i, text, ha='center', va='center', color=color, fontsize=8)

  ax.set_xticks(range(n))
  ax.set_yticks(range(n))
  ax.set_xticklabels(class_names, rotation=45, ha='right')
  ax.set_yticklabels(class_names)
  ax.set_xlabel('predicted')
  ax.set_ylabel('true')
  ax.set_title(title)
  plt.tight_layout()
  return finish_plot(fig, save_path)


def show_images(x, y, preds=None, class_names=('Real', 'AI'), n=16, title=None, save_path=None):
  # Show the first n images of a batch (B) with their labels.
  # x is a batch of normalized tensors (B, 3, H, W), y the true labels.
  # If preds is given, wrong predictions say what the model guessed, e.g. 'Real (pred AI)'.
  n = min(n, len(x))
  cols = 8
  rows = int(np.ceil(n / cols))

  fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.3 * rows))
  axes = np.array(axes).reshape(-1)
  for i, ax in enumerate(axes):
    ax.axis('off')
    if i >= n:
      continue
    img = np.asarray(x[i].cpu()).transpose(1, 2, 0)  # (3, H, W) -> (H, W, 3)
    img = np.clip(img * STD + MEAN, 0, 1) # undo the normalization
    ax.imshow(img)

    image_title = class_names[int(y[i])]
    if preds is not None and int(preds[i]) != int(y[i]):
      image_title += ' (pred ' + class_names[int(preds[i])] + ')'
    ax.set_title(image_title, fontsize=8)
  if title is not None:
    fig.suptitle(title)
  plt.tight_layout()
  return finish_plot(fig, save_path)
