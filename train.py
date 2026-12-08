# Training and evaluation functions shared by the notebooks in Src/ and Models/.
#
# To use it from a notebook in Src/ or Models/:
#   import sys
#   sys.path.append('..')        # for train.py
#   sys.path.append('../Data')   # for preprocess.py
#   from train import train, evaluate, accuracy_by_generator
#   from preprocess import get_dataloaders # training and validation loaders, see preprocess.py

import copy, time
import torch
from tqdm.auto import tqdm  # progress bars that work in notebooks and in the terminal


def get_preds(outputs):
  # Turn the model outputs into predicted labels
  if outputs.shape[1] == 1:
    return (outputs[:, 0] > 0).long()
  return outputs.argmax(dim=1)


def compute_loss(loss_fn, outputs, y):
  if outputs.shape[1] == 1:
    return loss_fn(outputs[:, 0], y.float()) # BCE wants float labels with the same shape as the outputs
  return loss_fn(outputs, y)


def train_one_epoch(model, loader, loss_fn, optimizer, device):
  # One pass over the training set. Returns the average loss and the accuracy.
  model.train()
  # Keep metrics on the device: .item() would make the CPU wait for CUDA.
  total_loss = torch.zeros((), device=device, dtype=torch.float64)
  correct = torch.zeros((), device=device, dtype=torch.int64)
  n = 0

  bar = tqdm(loader, desc='train', leave=False)
  for batch_index, (x, y) in enumerate(bar, start=1):
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    optimizer.zero_grad()
    outputs = model(x)
    loss = compute_loss(loss_fn, outputs, y)
    loss.backward()
    optimizer.step()

    total_loss.add_(loss.detach().to(torch.float64) * x.size(0))
    correct.add_((get_preds(outputs.detach()) == y).sum())
    n = n + x.size(0)
    # Refresh live metrics occasionally instead of synchronizing every batch.
    if batch_index % 50 == 0:
      bar.set_postfix(loss=f'{total_loss.item() / n:.4f}', acc=f'{correct.item() / n:.4f}')
  return total_loss.item() / n, correct.item() / n


def evaluate(model, loader, loss_fn, device):
  # Average loss and accuracy on a validation or test set (no training)
  model.eval()
  total_loss = torch.zeros((), device=device, dtype=torch.float64)
  correct = torch.zeros((), device=device, dtype=torch.int64)
  n = 0
  
  with torch.no_grad():
    for x, y in tqdm(loader, desc='eval', leave=False):
      x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
      outputs = model(x)
      loss = compute_loss(loss_fn, outputs, y)
      total_loss.add_(loss.to(torch.float64) * x.size(0))
      correct.add_((get_preds(outputs) == y).sum())
      n = n + x.size(0)
  return total_loss.item() / n, correct.item() / n


def train(model, train_loader, val_loader, loss_fn, optimizer, device, num_epochs=20, patience=3, epsilon=1e-3, scheduler=None, save_path=None):
  # Train the model.
  # save_path: if not None, save the best model weights to this path (best validation loss)
  model.to(device)
  history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
  best_loss = float('inf')
  best_weights = copy.deepcopy(model.state_dict())
  best_epoch = 0
  epochs_no_improve = 0

  for epoch in range(num_epochs):
    start = time.time()
    train_loss, train_acc = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, loss_fn, device)
    if scheduler is not None:
      scheduler.step()

    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    print(f'Epoch {epoch + 1}/{num_epochs} | train loss {train_loss:.4f}, acc {train_acc:.4f} '
          f'| val loss {val_loss:.4f}, acc {val_acc:.4f} | {time.time() - start:.0f}s')

    # Early stopping (patience and epsilon are used to determine if the validation loss has improved)
    if val_loss < best_loss - epsilon:
      best_loss = val_loss
      best_weights = copy.deepcopy(model.state_dict())
      best_epoch = epoch + 1
      epochs_no_improve = 0
      if save_path is not None:
        torch.save(best_weights, save_path)
    else:
      epochs_no_improve += 1
      if epochs_no_improve >= patience:
        print('Early stopping, no improvement for', patience, 'epochs')
        break

  print('Best epoch:', best_epoch, 'with val loss', round(best_loss, 4))
  model.load_state_dict(best_weights)
  return model, history


def predict(model, loader, device):
  # Predicted and true labels for every image in the loader, in-order
  model.eval()
  all_preds, all_labels = [], []

  with torch.no_grad():
    for x, y in tqdm(loader, desc='predict', leave=False):
      outputs = model(x.to(device, non_blocking=True))
      all_preds.append(get_preds(outputs).cpu())
      all_labels.append(y)

  return torch.cat(all_preds), torch.cat(all_labels)


def accuracy_by_generator(model, loader, device):
  # Accuracy for each generator folder (AI and Real images together).
  # NOTE: It only works with a loader that doesn't shuffle (val or test) from get_dataloaders
  preds, labels = predict(model, loader, device)
  rows = loader.dataset.rows
  results = {}
  
  for g in sorted(set(r['generator'] for r in rows)):
    idx = [i for i, r in enumerate(rows) if r['generator'] == g]
    results[g] = (preds[idx] == labels[idx]).float().mean().item()
    print(g, round(results[g], 4))
  
  return results
