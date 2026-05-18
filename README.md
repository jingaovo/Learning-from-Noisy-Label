# Learning from Noisy Labels

This project explores robust methodologies for training image classification models in the presence of corrupted or noisy labels. It leverages the power of self-supervised foundation models (**DINOv2**) as fixed feature extractors and compares various robust optimization objectives.

**Author:** Jin Gao  
**Project Context:** Deep Learning / Machine Learning Research

## Project Overview

Training on large-scale datasets often involves dealing with noisy labels from web-scraping or low-cost human annotation. This project implements and evaluates strategies to mitigate the impact of such noise on model performance, specifically focusing on the CIFAR-10 dataset.

### Key Components:
- **Feature Extraction:** Uses **DINOv2 (ViT-S/14)** as a robust, fixed backbone to prevent label noise from corrupting low-level visual features.
- **Noise Simulation:** Implements both **Symmetric** (random) and **Asymmetric** (semantic confusion, e.g., Cat ↔ Dog) noise models.
- **Robust Loss Functions:** Implementation and comparison of:
  - Standard Cross-Entropy (Baseline)
  - **Generalized Cross Entropy (GCE)**
  - **Soft Bootstrapping**
- **Human Annotation Tool:** A custom CLI utility for manual data labeling to simulate human-generated label noise.

## Repository Structure

```text
.
├── noisy_labels.ipynb   # Main experimental notebook
├── human_labels.json    # Sample human-annotated labels
├── mylibs/
│   ├── annotator.py     # CLI tool for manual image labeling
│   ├── data_utils.py    # NoisyCIFAR10 dataset wrapper & feature pre-computation
│   └── models.py        # DINOv2 backbone and robust loss implementations
├── data/                # (Ignored) Dataset storage
└── images/              # Result visualizations
```

## Setup & Installation

### Requirements
- Python 3.8+
- PyTorch 2.0+
- TorchVision
- Matplotlib, NumPy, Tqdm

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/jingaovo/Learning-from-Noisy-Label.git
   cd Learning-from-Noisy-Label
   ```
2. Install dependencies:
   ```bash
   pip install torch torchvision matplotlib numpy tqdm
   ```

## Usage

### 1. Running the Experiments
Open and run `noisy_labels.ipynb` to see the performance comparisons between different loss functions across various noise levels (0% to 80%).

### 2. Manual Labeling
To generate your own "human" label noise dataset, run the annotator tool:
```bash
python mylibs/annotator.py
```
This will open images sequentially and prompt for labels in the terminal.

## Results
The project demonstrates that while standard Cross-Entropy overfits to noise, robust loss functions like GCE and Soft Bootstrapping maintain significantly better generalization, especially when paired with strong fixed representations like DINOv2.

---
*Note: This project was developed as part of a machine learning coursework.*
