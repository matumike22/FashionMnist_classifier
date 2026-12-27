# Fashion-MNIST Classifier

A compact PyTorch residual convolutional network for classifying 28 × 28 grayscale clothing images into ten categories. The model combines residual connections, batch normalization, and a depthwise separable convolution to keep the parameter count small.

## Results

| Measure | Result |
| --- | --- |
| Trainable parameters | **53,522** |
| Historical peak five-fold validation accuracy | **93.49% at epoch 18** |
| Historical mean validation loss at that epoch | **0.2264** |
| Input | One-channel 28 × 28 image |
| Output | Ten unnormalized class scores |

The accuracy and loss above are historical experiment results for the 48-channel residual model with a depthwise separable convolution and a 4 × 4 pooled classifier head. They are validation results, not a held-out test score. The original experiment logs and a compatible trained checkpoint are not included, and the full five-fold experiment has not been rerun for this release. Results from new training runs can vary with hardware and library versions.

**No pretrained weights are included.** Train a checkpoint locally before running evaluation. Model weights and datasets are excluded from Git.

## Architecture

| Stage | Operation | Output shape per image |
| --- | --- | --- |
| Stem | 3 × 3 convolution, batch normalization, ReLU | 24 × 28 × 28 |
| Residual block 1 | 24 → 32 convolution; depthwise 3 × 3 + pointwise 1 × 1; projected shortcut | 32 × 28 × 28 |
| Pool | 2 × 2 max pooling | 32 × 14 × 14 |
| Residual block 2 | Two standard 3 × 3 convolutions; 32 → 48; projected shortcut | 48 × 14 × 14 |
| Pool | 2 × 2 max pooling | 48 × 7 × 7 |
| Feature aggregation | Adaptive average pooling | 48 × 4 × 4 |
| Classifier | Flatten and linear layer | 10 |

Both residual blocks use batch normalization and ReLU. In the first block, replacing a regular 32 → 32 convolution with a depthwise and pointwise pair reduces that operation from 9,216 to 1,312 weights, saving **7,904 parameters**.

## Setup

Use Python 3.12–3.14 and `uv`:

```bash
uv sync --locked
```

The locked Linux configuration installs CPU-only PyTorch. The `--gpu` option requires a separate environment with CUDA-enabled PyTorch and a compatible GPU. CPU training works without that option.

## Train

Run five-fold stratified cross-validation, then fit a fresh model on all 60,000 training images using the epoch with the highest mean validation accuracy (breaking ties with lower validation loss):

```bash
uv run python -m fashion_mnist.fashion_training --epochs 20
```

The training recipe uses Adam, a learning rate of 0.001, batch size 32, ordinary cross-entropy, and StepLR with a factor of 0.3 every five epochs. Fold assignment and training seeds are set to 0. Preprocessing converts pixels to tensors scaled to [0, 1]. Horizontal flips are optional and disabled by default.

To skip cross-validation and train on all training images for a specified duration:

```bash
uv run python -m fashion_mnist.fashion_training \
  --full-data --epochs 18 --output checkpoints/model_weights.pth
```

The full-data command produces no validation metrics. Without `--full-data`, `--epochs` controls the number of epochs evaluated per fold. Both modes save the final checkpoint to `checkpoints/model_weights.pth` unless `--output` is supplied. Reusing an output path overwrites that checkpoint.

Training downloads Fashion-MNIST into `data/` if needed. Add `--horizontal-flip` to experiment with training-only augmentation or `--gpu` in a CUDA-enabled environment.

## Evaluate

Evaluate your own compatible checkpoint on the separate 10,000-image test split:

```bash
uv run python -m fashion_mnist.evaluate \
  --checkpoint checkpoints/model_weights.pth --download
```

The command prints parameter count, test-set size, cross-entropy loss, and accuracy. Omit `--download` to require an existing local dataset. Use validation results for model selection, then use the test split for final evaluation.

## Explore and test

`visualise_dataset.ipynb` displays sample images and labels. Open it with a Jupyter-compatible editor using this project's Python environment.

Run the lightweight model and training checks:

```bash
uv run python -m unittest discover -s tests -v
```

The checks cover parameter count, output dimensions, gradients, configurable class counts, residual downsampling, a small synthetic training run, and command-line epoch/output handling. They do not reproduce the historical accuracy result.

## Docker

```bash
docker build -t fashion-mnist-classifier .
docker run --rm fashion-mnist-classifier
```

The default command displays evaluation help. To evaluate local weights, mount the checkpoint and dataset directories:

```bash
docker run --rm \
  -v "$PWD/checkpoints:/app/checkpoints:ro" \
  -v "$PWD/data:/app/data" \
  fashion-mnist-classifier \
  uv run python -m fashion_mnist.evaluate \
  --checkpoint checkpoints/model_weights.pth --download
```

The image includes neither data nor trained weights.

## Project layout

```text
fashion_mnist/
  fashion_model.py       Residual network architecture
  fashion_training.py    Cross-validation and full-data training
  engine.py              Training, evaluation, and dataset helpers
  evaluate.py            Checkpoint evaluation command
tests/test_model.py      Lightweight correctness checks
visualise_dataset.ipynb  Dataset exploration
```

Fashion-MNIST contains 60,000 training and 10,000 test images across T-shirt/top, trouser, dress, coat, sandal, shirt, sneaker, bag, ankle boot, and pullover categories. Dataset credit: Han Xiao, Kashif Rasul, and Roland Vollgraf, Zalando Research. See the [Fashion-MNIST project](https://github.com/zalandoresearch/fashion-mnist) for dataset documentation and licensing.
