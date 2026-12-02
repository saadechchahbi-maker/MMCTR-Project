
# MMCTR Project — Multimodal CTR Prediction

### WebConf 2025 — Multimodal CTR Prediction Challenge

![Python](https://img.shields.io/badge/Python-3.13-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![Kaggle](https://img.shields.io/badge/Platform-Kaggle-20BEFF)
![FuxiCTR](https://img.shields.io/badge/FuxiCTR-2.3.10-green)
![AUC](https://img.shields.io/badge/Best%20Validation%20AUC-0.739516-success)

## 1. Project Overview

This academic project addresses the Multimodal Click-Through Rate
Prediction Challenge (MMCTR) associated with WebConf 2025.

The main objective is to improve video recommendation performance
by exploiting multimodal representations and optimizing a deep
learning architecture for click-through rate prediction.

The project uses the MicroLens_1M_x2 dataset and the Deep Interest
Network (DIN) architecture implemented with PyTorch and FuxiCTR.

## 2. Project Objectives

- Understand and analyze the MicroLens dataset.
- Implement a reference DIN baseline.
- Optimize multimodal video embeddings (Task 1).
- Optimize the CTR prediction architecture (Task 2).
- Compare experimental results using AUC and LogLoss.
- Generate predictions for the entire test dataset.
- Document the methodology, experiments and results.

## 3. Dataset Description

The MicroLens_1M_x2 dataset contains user-video interactions,
historical behavior and multimodal video representations.

### Dataset Statistics

| Dataset | Number of Samples | Usage |
|---|---:|---:|
| Full Training Set | 6,155,540 | 50% |
| Selected Training Set | 3,077,770 | 100% |
| Validation Set | 340,220 | 100% |
| Test Set | 343,025 | 100% |
| Item Catalogue | 91,718 | Including padding |
| Multimodal Video Features | 91,717 | 100% |

A stratified sampling strategy was used to select 50% of the
training dataset while preserving the label distribution.

### Label Distribution

| Label | Samples | Percentage |
|---|---:|---:|
| Negative (0) | 2,462,216 | 80% |
| Positive (1) | 615,554 | 20% |

### Main Features

| Feature | Description |
|---|---|
| user_id | User identifier |
| item_id | Target video identifier |
| timestamp | Interaction timestamp |
| hist_seq | Historical video interactions |
| hist_seq_ts | Historical interaction timestamps |
| label | Binary target variable |
| likes_level | Video popularity based on likes |
| views_level | Video popularity based on views |
| item_tags | Video category tags |
| item_emb_d128 | Precomputed multimodal embedding |
| txt_emb_BERT | 768-dimensional textual embedding |
| img_emb_CLIPRN50 | 1024-dimensional visual embedding |

### Dataset Source

The original dataset is available on ModelScope:

[MicroLens_1M_x2 Dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)

Raw datasets are not included in this GitHub repository due to
their size. They must be downloaded separately.

## 4. Project Architecture

```mermaid
flowchart TD
    A[MicroLens_1M_x2 Dataset] --> B[Data Analysis and Preparation]
    B --> C[50% Training Set]
    B --> D[100% Validation Set]
    B --> E[100% Test Set]

    C --> F[E0 - Baseline DIN]
    C --> G[E1 - Multimodal Embedding Optimization]
    C --> H[E2 - DIN Architecture Optimization]

    G --> I[L2 Normalization]
    I --> J[BERT and CLIP Fusion]
    J --> K[PCA 128 Dimensions]
    K --> L[DIN Model]

    H --> M[Compact DIN with Dice]

    F --> N[Model Evaluation]
    L --> N
    M --> N
    D --> N

    N --> O[AUC and LogLoss Comparison]

    F --> P[Test Predictions]
    L --> P
    M --> P
    E --> P

    P --> Q[Codabench Submission Files]
```

## 5. Baseline Model — Experiment E0

The baseline uses the Deep Interest Network (DIN), which
models user interests through an attention mechanism applied
to historical interactions.

The baseline uses the original multimodal embeddings supplied
with the dataset.

### Configuration

| Parameter | Value |
|---|---|
| Model | DIN |
| Embedding Dimension | 32 |
| DNN Hidden Units | [1024, 512, 256] |
| Attention Hidden Units | [512, 256] |
| Activation Function | ReLU |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 1024 |
| Epochs | 3 |
| Dropout | 0.1 |
| Loss Function | Binary Cross-Entropy |
| Trainable Parameters | 4,567,298 |

### Baseline Results

- Validation AUC: 0.737327
- Validation LogLoss: 0.443154
- Training Time: 19.30 minutes

## 6. Task 1 — Multimodal Embedding Optimization (E1)

Task 1 focuses on improving the representation of videos
using textual and visual information.

### Proposed Method

L2-Normalized Multimodal Fusion with PCA.

The approach consists of:

1. Extracting the provided BERT textual embeddings.
2. Extracting the provided CLIP visual embeddings.
3. Applying L2 normalization to each modality separately.
4. Concatenating the normalized representations.
5. Reducing the resulting dimensionality using PCA.
6. Training DIN with the optimized embeddings.

### Multimodal Fusion Pipeline

```mermaid
flowchart LR
    A[BERT - 768 dimensions] --> C[L2 Normalization]
    B[CLIP - 1024 dimensions] --> D[L2 Normalization]
    C --> E[Concatenation - 1792 dimensions]
    D --> E
    E --> F[PCA - 128 dimensions]
    F --> G[Optimized Video Embeddings]
    G --> H[DIN]
```

PCA was fitted using 70,995 unique target videos from the
selected training set and then applied to the full video catalogue.

### PCA Results

| Metric | Value |
|---|---:|
| Textual Dimensions | 768 |
| Visual Dimensions | 1024 |
| Fused Dimensions | 1792 |
| Final Dimensions | 128 |
| Explained Variance | 80.67% |

### Task 1 Results

- Validation AUC: 0.738105
- Validation LogLoss: 0.441764
- Absolute AUC Improvement: +0.000778
- Training Time: 18.48 minutes

## 7. Task 2 — DIN Architecture Optimization (E2)

Task 2 focuses on improving the CTR prediction model while
reducing its computational complexity.

The optimized DIN uses the original multimodal embeddings
to evaluate the architectural changes separately from Task 1.

### Proposed Improvements

- Replace ReLU with Dice activation.
- Reduce the DNN hidden layer dimensions.
- Reduce the attention network dimensions.
- Increase dropout to improve regularization.
- Reduce the total number of trainable parameters.

### Architecture Comparison

| Parameter | Baseline E0 | Optimized E2 |
|---|---|---|
| DNN Layers | [1024, 512, 256] | [512, 256, 128] |
| Attention Layers | [512, 256] | [256, 128] |
| DNN Activation | ReLU | Dice |
| Attention Activation | ReLU | Dice |
| Dropout | 0.1 | 0.2 |
| Parameters | 4,567,298 | 3,746,050 |

The optimized architecture reduces the number of trainable
parameters by 17.98%.

### Training History

| Epoch | Training Loss | Validation AUC |
|---:|---:|---:|
| 1 | 0.464491 | 0.725766 |
| 2 | 0.440519 | 0.737727 |
| 3 | 0.425200 | 0.739516 |

### Task 2 Results

- Validation AUC: 0.739516
- Validation LogLoss: 0.440721
- Absolute AUC Improvement: +0.002189
- Parameter Reduction: 17.98%
- Training Time: 18.84 minutes

## 8. Experimental Results

All three experiments use the same selected training set
and the complete validation set.

| Experiment | Method | AUC | LogLoss | Training Time |
|---|---|---:|---:|---:|
| E0 | Baseline DIN | 0.737327 | 0.443154 | 19.30 min |
| E1 | L2 Fusion + PCA + DIN | 0.738105 | 0.441764 | 18.48 min |
| E2 | Optimized DIN + Dice | **0.739516** | **0.440721** | 18.84 min |

### Best Performing Model

Experiment E2 achieved the highest validation AUC and the
lowest validation LogLoss among the three completed experiments.

Compared with the baseline:

- Relative AUC improvement: 0.297%.
- Relative LogLoss reduction: 0.549%.
- Parameter reduction: 17.98%.

## 9. Test Predictions and Submission

Predictions were generated for all 343,025 test samples
for each completed experiment.

| Experiment | Predictions | Test Coverage | Missing Predictions |
|---|---:|---:|---:|
| E0 | 343,025 | 100% | 0 |
| E1 | 343,025 | 100% | 0 |
| E2 | 343,025 | 100% | 0 |

The prediction files follow the competition format:

| ID | Task1&2 |
|---:|---:|
| 0 | 0.105118 |
| 1 | 0.260209 |
| 2 | 0.294714 |

The values above are examples from Experiment E2.

### Competition Platform

[MMCTR Competition — Codabench](https://www.codabench.org/competitions/5372/#/participate-tab)

Codabench username: `saad-ehchahbi`

A baseline submission was uploaded, but an official test AUC
score was not obtained.

Since test labels are unavailable, all reported AUC and
LogLoss values are validation metrics, not official test scores.

## 10. Technologies and Environment

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning |
| FuxiCTR | CTR prediction framework |
| Polars | Efficient data processing |
| Pandas | Data analysis |
| NumPy | Numerical computation |
| Scikit-learn | PCA and machine learning |
| Matplotlib | Result visualization |
| Kaggle | GPU training environment |
| GitHub | Project documentation and version control |
| Codabench | Competition submission |

### Training Environment

- Platform: Kaggle Notebooks
- Available Accelerator: NVIDIA Tesla T4 x2
- Training Device: One NVIDIA Tesla T4 GPU
- Python: 3.13
- FuxiCTR: 2.3.10
- Random Seed: 20242025

## 11. Installation and Execution

Clone this repository:

```bash
git clone https://github.com/saadechchahbi-maker/MMCTR-Project.git
cd MMCTR-Project
```

Install the main dependencies:

```bash
pip install fuxictr==2.3.10 torch numpy pandas polars
pip install scikit-learn scipy pyarrow h5py pyyaml
pip install tqdm matplotlib joblib psutil ray
```

Download the original MicroLens_1M_x2 dataset separately.

The experimental notebook uses Kaggle-specific paths and
saved experiment artifacts. These paths must be adapted
when running the project in another environment.

The final presentation notebook loads previously saved
results without retraining the models.

Some saved artifacts are currently stored in private Kaggle
datasets. Access to these artifacts is required to execute
the presentation notebook from scratch.

## 12. Repository Structure

```text
MMCTR-Project/
|
|-- README.md
|-- .gitignore
|-- mmctr-task1-task2-.ipynb
|-- mmctr-final-project.ipynb
```

### Notebooks

- [Experimental Notebook](mmctr-task1-task2-.ipynb)

  Contains the development process, data preparation,
  model training, optimization and evaluation.

- [Final Presentation Notebook](mmctr-final-project.ipynb)

  Presents the methodology, saved experimental results,
  comparisons, visualizations and conclusions.

## 13. Graphical Abstract

The graphical abstract will illustrate the complete workflow,
from data preparation and multimodal feature processing
to model training, evaluation and test predictions.

Status: To be added.

## 14. Video Presentation

A short presentation video of 3–6 minutes will explain:

- The project objectives.
- The dataset and preprocessing.
- The baseline DIN architecture.
- Task 1 and Task 2 methodologies.
- Experimental results and model comparison.
- Conclusions and limitations.

Status: To be added.

## 15. Limitations and Future Work

### Limitations

- Only 50% of the training dataset was used.
- Official test AUC scores were not obtained.
- Improvements were evaluated on the validation dataset.
- Statistical significance was not established.
- Multiple architectural changes were introduced together
  in E2, so their individual effects were not isolated.

### Future Work

- Combine the optimized multimodal embeddings with
  the optimized DIN architecture.
- Evaluate performance using the complete training set.
- Investigate additional multimodal fusion strategies.
- Conduct repeated experiments with different random seeds.

## 16. Conclusion

The experimental results indicate that multimodal embedding
optimization and DIN architecture optimization can improve
validation performance for CTR prediction.

Experiment E2 achieved the best observed validation results
with an AUC of 0.739516 while reducing the number of
trainable parameters by 17.98%.

## 17. References

- [Official MMCTR Challenge Repository](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [MicroLens_1M_x2 Dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)
- [FuxiCTR Framework](https://github.com/reczoo/FuxiCTR)
- [Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Codabench Competition](https://www.codabench.org/competitions/5372/#/participate-tab)

---

Academic Machine Learning Project — MMCTR Challenge
