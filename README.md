# ECE1553 Final Project: Data Authenticity

This repository contains the code and experiments for our ECE1553 final project on distinguishing real photographs from AI-generated images. We use a 160,000-image subset of GenImage covering eight generators and compare a CNN, a Vision Transformer (ViT) trained from scratch, and a GenDet-style detector built on pretrained features.

## Experiments

All experiments use the train/validation/test assignments in `Data/labels.csv` (80%/10%/10%, split within each generator's AI and Real folders).

1. **Image classification and generator identification** — [01_classification.ipynb](Src/01_classification.ipynb)

   Train the CNN and ViT to predict nine classes: Real or one of eight AI generators. Select hyperparameters using validation loss, then report nine-class accuracy, macro recall, generator identification accuracy, and real-versus-AI detection accuracy on the test set.

2. **Cross-generator generalization** — [02_generalization.ipynb](Src/02_generalization.ipynb)

   Train binary real-versus-AI classifiers on seven generator sources and hold out the eighth (`wukong` by default), including its paired Real folder, from training and validation. Compare performance on seen and unseen test sources to measure how well detection transfers to a new generator.

3. **Robustness to image modifications** — [03_robustness.ipynb](Src/03_robustness.ipynb)

   Evaluate Experiment 1 checkpoints under JPEG compression, downscaling and upscaling, Gaussian noise, and a combined modification, without retraining. Compare classification accuracy and AI/Real recall against clean images to identify sensitivity to image processing and possible dataset shortcuts.

4. **Debiased training and generalization** — [04_debiased.ipynb](Src/04_debiased.ipynb)

   Compare the original pipeline with native-resolution cropping and JPEG re-encoding of both classes, plus random blur and JPEG quality during training, to reduce format and resizing shortcuts. Train and validate binary CNN and ViT classifiers on Stable Diffusion v1.4 only, test across all eight generators, and repeat selected robustness checks. Images smaller than the crop are still upscaled.

5. **GenDet-style teacher–student detection** — [05_gendet.ipynb](Src/05_gendet.ipynb)

   Extract frozen ImageNet-pretrained ViT-B/16 features using the debiased pipeline, then train a supervised teacher and a student that matches the teacher on real images and disagrees on AI images. Compare discrepancy scores and a learned discrepancy classifier, with and without an adversarial feature augmenter, against the teacher baseline. Train on Stable Diffusion v1.4 and evaluate generalization and robustness across all generators.

6. **Embedding analysis and visualization** — [06_embedding_analysis_and_visualization.ipynb](Src/06_embedding_analysis_and_visualization.ipynb)

   Reuse Experiment 1 models to extract 128-dimensional CNN embeddings and 192-dimensional ViT embeddings. Compare PCA, an autoencoder, and a variational autoencoder as two-dimensional visualizations to explore how real images and different generators cluster in each model's representation.

## Repository structure

| Path | Contents |
| --- | --- |
| `Data/` | Image subset in `Data_set/`, shared `labels.csv`, and `data_util.ipynb` for exploration and split creation. |
| `Models/` | Model definitions: CNN, ViT from scratch, pretrained ViT-B/16, and GenDet components. |
| `Src/` | Experiments 1–6; file 7 assembles figures from saved results. |
| `Results/` | Checkpoints, predictions, metrics, cached features, and plots organized by experiment and model. |
| `utility/` | Shared preprocessing (`preprocess.py`, `debias.py`), image modifications (`augment.py`), training (`train.py`), and plotting (`plot.py`). |

## How to run locally

### 1. Clone the repository

Install Git and Python 3.11 or newer, then clone the project. The repository includes the image subset and saved results, so cloning can take a while and requires substantial disk space.

```sh
git clone https://github.com/dasha-moskv/Data-Authenticity_ECE1553.git
cd Data-Authenticity_ECE1553
```

### 2. Set up the environment

Create a virtual environment from the repository root:

```sh
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```sh
source .venv/bin/activate
```

For the NVIDIA CUDA 12.8 setup used in this project, install PyTorch with the command below before installing the remaining requirements. This step is optional for CPU use.

```sh
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
```

Install the project dependencies:

```sh
python -m pip install -r requirements.txt
```

The `uv.lock` file is not needed for these steps, but is included so anyone using `uv` can recreate the same dependency versions. A compatible NVIDIA GPU and driver are recommended for training; the notebooks fall back to CPU when CUDA is unavailable.

In VS Code, open a notebook from `Src/`, click **Select Kernel**, and choose the Python environment in `.venv`. Use the Python and Jupyter extensions for notebook support.
