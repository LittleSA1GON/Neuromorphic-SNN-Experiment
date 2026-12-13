# Neuromorphic SNN Experiment: SNN vs. ANN on CIFAR-10

CMPE 257 final project by **Ethan Vu** and **Marcus Vu**.

Repository: <https://github.com/LittleSA1GON/Neuromorphic-SNN-Experiment>

## Overview

ANNs need a lot of power to train and run, and that cost keeps growing as models get bigger. Spiking neural networks (SNNs) only do work when a neuron fires, which could make them a much cheaper alternative on hardware built for them. In this project we train a CNN and an SNN with the same layers on CIFAR-10 and compare accuracy, training time, inference speed, GPU memory, measured GPU energy and the estimated energy on neuromorphic hardware.

The SNN reproduces the method of [*Temporal Effective Batch Normalization in Spiking Neural Networks*](https://proceedings.neurips.cc/paper_files/paper/2022/hash/de2ad3ed44ee4e675b3be42aa0b615d0-Abstract-Conference.html) (Duan et al., NeurIPS 2022). The paper's problem is that ordinary batch norm ignores the time dimension of an SNN, so the distribution of inputs to the spiking neurons drifts from one time step to the next. TEBN normalizes over the batch and all time steps together, then rescales each time step with its own learned weight, which the authors show smooths the loss landscape and stabilizes gradients.

## Method

### Spiking neuron (LIF)

Each layer's spiking neuron is a leaky integrate-and-fire neuron with a hard reset. For input current $I[t]$ at time step $t$:

$$u[t] = \lambda\,u[t-1] + I[t], \qquad s[t] = \Theta\big(u[t] - V_{th}\big), \qquad u[t] \leftarrow u[t]\,(1 - s[t])$$

with leak $\lambda = 0.5$, threshold $V_{th} = 1.0$ and $u[0] = 0$. $\Theta$ is the step function, so $s[t] \in \{0, 1\}$.

### Surrogate gradient

The step function has zero gradient almost everywhere, so backpropagation uses a triangle-shaped surrogate in the backward pass:

$$\frac{\partial s}{\partial u} \approx \max\big(0,\ 1 - |u - V_{th}|\big)$$

### TEBN

For a feature map $x[t]$ of shape `[batch, time, C, H, W]`, the mean $\mu$ and variance $\sigma^2$ of each channel are computed over the batch, all $T$ time steps and the spatial positions together. Each time step then gets its own learned scale $p[t]$ (initialized to 1):

$$y[t] = p[t]\left(\gamma\,\frac{x[t]-\mu}{\sqrt{\sigma^2+\epsilon}} + \beta\right)$$

### Architecture

Both models use the same VGG-style layers (6 conv + 2 linear). The SNN replaces BatchNorm with TEBN and ReLU with LIF neurons, and runs for $T = 4$ time steps.

| Stage | CNN (ANN) | SNN |
|---|---|---|
| Block 1 | 2 x [Conv3x3(64), BN, ReLU], MaxPool | 2 x [Conv3x3(64), TEBN, LIF], MaxPool |
| Block 2 | 2 x [Conv3x3(128), BN, ReLU], MaxPool | 2 x [Conv3x3(128), TEBN, LIF], MaxPool |
| Block 3 | 2 x [Conv3x3(256), BN, ReLU], MaxPool | 2 x [Conv3x3(256), TEBN, LIF], MaxPool |
| Classifier | Linear(4096, 256), ReLU, Linear(256, 10) | Linear(4096, 256), LIF, Linear(256, 10) |
| Input / output | one forward pass | image repeated at every time step (direct encoding); logits averaged over time |

### Training

Both models use the same settings, set in the configuration cell of the notebook:

| Setting | Value |
|---|---|
| Loss | Cross-entropy (on the time-averaged logits for the SNN) |
| Optimizer | SGD, momentum 0.9, Nesterov, weight decay 5e-4 |
| Learning rate | 0.05 with cosine annealing over all epochs |
| Epochs | 30 |
| Batch size | 128 (train), 256 (test) |
| SNN time steps $T$ | 4 |
| Random seed | 42 |
| Checkpoint | the epoch with the best test accuracy is kept and reloaded |

### Dataset and preprocessing

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html): 60,000 32x32 colour images in 10 classes (50,000 train, 10,000 test). The notebook downloads it with `torchvision.datasets.CIFAR10` into `data/` on the first run (about 170 MB), so the raw files are not committed. Training images get a random crop (padding 4), horizontal flip, colour jitter (p = 0.5) and rotation of up to 10 degrees; all images are normalized with the CIFAR-10 channel mean and standard deviation.

### Metrics

| Metric | How it is measured |
|---|---|
| Accuracy | Top-1 on the CIFAR-10 test set |
| Training time | Wall-clock time per epoch and in total |
| Inference speed | Throughput over the test set (images/s) and mean latency of 100 single-image passes |
| GPU memory | Peak allocated memory during training and inference |
| GPU energy | Board power sampled with NVML every 0.1 s, averaged and multiplied by elapsed time |
| Theoretical energy | Operation counts from forward hooks: CNN = MACs x 4.6 pJ; SNN = first-layer MACs x 4.6 pJ + spike-driven additions x 0.9 pJ (45 nm figures from Horowitz, 2014) |
| Spike activity | Firing rate of each LIF layer, and the learned TEBN scales $p[t]$ |

## Results

Kaggle, Tesla T4, PyTorch 2.11, 30 epochs, batch 128, $T = 4$.

| Metric | CNN (ANN) | SNN (TEBN) | SNN / CNN |
|---|---|---|---|
| Best test accuracy | 91.78% | 89.98% | 0.98x |
| Training time | 11.6 min | 54.8 min | 4.73x |
| Training energy (GPU) | 42.4 kJ | 214.8 kJ | 5.06x |
| Peak GPU memory (train) | 488 MB | 3,360 MB | 6.89x |
| Inference throughput | 6,638 img/s | 1,631 img/s | 0.25x |
| Single-image latency | 1.26 ms | 5.85 ms | 4.64x |
| Measured GPU energy / image | 9.52 mJ | 40.01 mJ | 4.20x |
| Est. neuromorphic energy / image | 707.6 µJ | 81.9 µJ | 0.12x |
| Average firing rate | - | 8.53% | - |

### Comparison with the paper

TEBN results reported by Duan et al. on CIFAR-10 at $T = 4$, without cutout augmentation:

| Model | Accuracy |
|---|---|
| VGG-9, TEBN (paper) | 92.81% |
| 7-layer CNN, TEBN (paper) | 92.65% |
| ResNet-19, TEBN (paper) | 94.70% |
| **Our 8-layer VGG-style SNN, TEBN** | **89.98%** |

Our SNN is about 2.7 points below the paper's networks of similar size. The main reasons are the much shorter training schedule (30 epochs), a network without the paper's tuning, and a single run with one seed.

### Analysis

- **Accuracy:** the SNN comes within 1.8 points of the identical CNN, so spiking neurons with TEBN cost little accuracy on CIFAR-10.
- **On a GPU the SNN is about 4-5x more expensive.** Every layer runs once per time step ($T = 4$), and the GPU multiplies every input, including the roughly 90% that are zero because the neuron did not spike. Average power was similar for both models, so the energy gap comes from the longer run time. Memory is about 7x higher because activations are stored for all time steps for backpropagation through time.
- **On neuromorphic hardware the picture flips.** With only 8.5% of neurons firing, the operation-count estimate puts the SNN at about 8.6x less energy per image than the CNN.

### Limitations

- The best epoch is chosen by test accuracy, with no separate validation split, so both accuracies are slightly optimistic.
- Each model was trained once with one seed, so there are no error bars.
- GPU energy is board-level power from NVML and includes idle power.
- The neuromorphic estimate counts arithmetic only. It ignores memory access, routing and static power, so real chips would use more.
- The TEBN vs. plain batch-norm ablation is implemented in the notebook but was not run (`RUN_TEBN_COMPARISON = False`).

The SNN comes within 1.8 points of the CNN. On a GPU it costs about 4x more, because every layer runs once per time step and the GPU can't skip neurons that don't spike. With only about 8.5% of neurons firing, the operation-count estimate says it would use about 8.6x less energy on neuromorphic hardware.

## Repo layout

```
notebooks/snn_vs_ann_tebn.ipynb   the full experiment: data, models, training, measurements, plots
tests/test_local_gpu.py           unit tests for the device-selection code in the notebook
docs/proposal.pdf                 project proposal
docs/speaker_notes.pdf / .txt     speaker notes for the presentation
outputs/                          created by the notebook: results table, plots and checkpoints
requirements.txt                  Python packages
```

## Reproducing the results

The whole experiment is one notebook. A full run on a Tesla T4 takes a little over an hour (about 12 minutes for the CNN and 55 for the SNN, plus measurements).

### On Kaggle (used for the results above)

1. In Kaggle, create a notebook and use **File -> Import Notebook** to upload `notebooks/snn_vs_ann_tebn.ipynb`.
2. Under **Settings**, set the accelerator to **GPU T4** (the notebook uses one GPU) and turn **Internet on** (needed to download CIFAR-10). Avoid the P100; recent PyTorch builds do not support it.
3. For a quick check, change the line `QUICK_RUN = ...` in the configuration cell to `QUICK_RUN = True` (2,000 training images, 1,000 test images, 2 epochs) and run all cells.
4. Set it back to `False` and run **Save Version -> Save & Run All** for the full experiment. Results are in the version's **Output** tab.

### Locally (NVIDIA GPU or CPU)

Requires Python 3.10 or newer. Install a matching `torch` / `torchvision` pair for your OS, GPU and driver from the [official PyTorch selector](https://pytorch.org/get-started/locally/) into the same environment the Jupyter kernel uses, then the other packages:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
# Install the compatible PyTorch pair from the official selector first.
python -m pip install -r requirements.txt
```

Optional settings are read from environment variables when the notebook starts:

| Variable | Default | Purpose |
|---|---|---|
| `SNN_DEVICE` | `auto` | `auto` uses CUDA if available, otherwise CPU; `cpu` forces CPU; `cuda:N` requires that GPU |
| `SNN_BATCH_SIZE` | `128` | lower it (e.g. `64`) if the SNN runs out of GPU memory |
| `SNN_NUM_WORKERS` | `0` on Windows, `2` elsewhere | DataLoader workers |
| `SNN_QUICK_RUN` | `0` | `1` runs the small two-epoch check |

```powershell
$env:SNN_DEVICE = "cuda:0"
$env:SNN_BATCH_SIZE = "64"
$env:SNN_QUICK_RUN = "1"
jupyter notebook notebooks/snn_vs_ann_tebn.ipynb
```

Run all cells. Unset `SNN_QUICK_RUN` (or set it to `0`) for the full run. The setup cell prints the device, the PyTorch/CUDA build and the GPU name, and runs a small CUDA operation before training so problems show up early. Older cards such as the GTX 1080 Ti (compute capability 6.1) need a PyTorch build that still includes that architecture; see [previous PyTorch versions](https://pytorch.org/get-started/previous-versions/) if the current one does not. GPU power readings are optional and only recorded when NVML can identify the selected GPU.

### Outputs

The notebook writes to `outputs/`:

| File | Contents |
|---|---|
| `ann_vs_snn_results.csv` | the results table above |
| `ann_vs_snn.png` | test accuracy and training loss per epoch for both models |
| `cnn.pt`, `snn_tebn.pt` | best checkpoints (not committed, see `.gitignore`) |

The firing-rate and TEBN-scale plots are shown inline in the notebook.

### Tests

```powershell
python -m unittest discover -s tests -p test_local_gpu.py -v
```

These check the notebook's device-selection logic (CPU fallback, explicit GPU index, error messages) without training or downloading data.

Marcus's speaker notes for slides 2, 3, 4 part 1, 5, 6 and 10 are in [PDF](docs/speaker_notes.pdf) and [editable text](docs/speaker_notes.txt).

CIFAR-10 downloads automatically the first time you run it. Results and plots are saved to `outputs/` (on Kaggle, download them from the Output tab and put them in `outputs/`).

## Team contributions

| Ethan Vu | Marcus Vu |
|---|---|
| SNN and TEBN implementation | CIFAR-10 preprocessing |
| Spike activity and SNN experiments | CNN baseline |
| Metrics and comparison | Metrics and comparison |
| | Local GPU setup and tests |

## References

1. C. Duan, J. Ding, S. Chen, Z. Yu and T. Huang, "Temporal Effective Batch Normalization in Spiking Neural Networks," *NeurIPS*, 2022.
2. E. O. Neftci, H. Mostafa and F. Zenke, "Surrogate Gradient Learning in Spiking Neural Networks," *IEEE Signal Processing Magazine*, 2019.
3. M. Horowitz, "Computing's Energy Problem (and what we can do about it)," *IEEE ISSCC*, 2014.
4. A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Tech. Rep., University of Toronto, 2009.
