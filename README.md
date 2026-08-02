# CIFAR-10 Image Classification with PyTorch

Comparison of a linear model, a multilayer perceptron (MLP), and a convolutional neural network (CNN) on CIFAR-10. The models use the same data split, augmentation policy, optimiser settings, 15-epoch budget, and validation-based checkpoint rule.

[Open the executed notebook](./CIFAR10_classifier.ipynb)

## Results

| Model | Test accuracy | Test loss | Parameters | Best epoch |
|---|---:|---:|---:|---:|
| Linear model | 38.14% | 1.7821 | 30,840 | 15 |
| MLP (128 hidden units) | 48.67% | 1.4556 | 394,634 | 15 |
| CNN | **75.83%** | **0.6853** | 52,266 | 15 |

The CNN exceeds the MLP by 27.16 percentage points and the linear model by 37.69 points. It uses about 7.5 times fewer parameters than the MLP. These results apply to the architectures and training configuration used in the notebook.

Per-class analysis of the CNN found:

- Highest recall: automobile, 90.0%
- Lowest recall: cat, 57.7%
- Most frequent errors: dog → cat (162), cat → dog (152), and cat → bird (82)

The CNN also classified 7 of 10 external images correctly. That sample is included as a qualitative check and is not treated as a benchmark.

## Method

[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) contains 60,000 32×32 colour images in ten balanced classes.

| Split | Images | Use |
|---|---:|---|
| Training | 45,000 | Optimisation with random crop and horizontal-flip augmentation |
| Validation | 5,000 | Checkpoint selection |
| Test | 10,000 | Evaluation after checkpoint selection |

All models use cross-entropy loss, AdamW with weight decay, and cosine learning-rate decay. Metrics are accumulated per image rather than averaged per batch. The test set is not used to select checkpoints.

## CNN architecture

```text
Input: 3 × 32 × 32
  → two 3×3 convolutions + ReLU + max pooling
  → two 3×3 convolutions + ReLU + max pooling
  → two 3×3 convolutions + ReLU + max pooling
  → flatten + dropout (0.25) + linear classifier
Output: 10 logits
```

The CNN has 32 feature channels in each convolutional block and 52,266 trainable parameters.

## Notebook contents

- Deterministic train/validation/test setup
- Data augmentation and CIFAR-10 normalisation
- Training and comparison of three architectures
- Learning curves and parameter counts
- Confusion matrix and per-class recall
- Checkpoint save/reload verification
- Predictions on test and external images

## Running the notebook

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision matplotlib numpy pandas Pillow tqdm jupyter
jupyter notebook CIFAR10_classifier.ipynb
```

In Jupyter, select **Restart Kernel and Run All Cells**. CIFAR-10 downloads automatically to the ignored `data/` directory. CUDA is used when available, with a CPU fallback.

The recorded run used PyTorch 2.13.0, torchvision 0.28.0, and CUDA. Exact results can differ across software versions and hardware despite fixed seeds and deterministic settings.

## Repository contents

```text
.
├── README.md
├── CIFAR10_classifier.ipynb
├── custom_test_images/
└── .gitignore
```

Downloaded datasets, checkpoints, virtual environments, caches, and unrelated classroom files are excluded by `.gitignore`.

## Limitations

- The 15-epoch schedule may stop before convergence.
- One optimiser configuration is shared across architectures.
- CIFAR-10 does not represent production image distributions.
- Confidence scores are not calibrated.
- The external-image sample contains only ten images.

## AI assistance disclosure

Generative AI was used to help adapt classroom examples from FashionMNIST to CIFAR-10, draft some visualisation and inference code, and edit documentation. The author selected the experiments, integrated the code, ran the notebook, and reviewed the outputs.
