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
- Combine Task 1 and Task 2 in a fourth experiment (E3).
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
    A[MicroLens_1M_x2] --> B[Data preparation]
    B --> C[50% stratified training set]
    B --> D[100% validation set]
    B --> E[100% test set]
    A --> F[Original 128D embeddings]
    A --> G[BERT and CLIP features]
    G --> H[L2 normalization per modality]
    H --> I[Concatenation and PCA128]
    F --> J[E0 - Baseline DIN]
    I --> K[E1 - Baseline DIN]
    F --> L[E2 - Optimized DIN]
    I --> M[E3 - Optimized DIN]
    C --> J & K & L & M
    J & K & L & M --> N[Validation evaluation]
    D --> N
    N --> O[AUC and LogLoss comparison]
    J & K & L & M --> P[Full test predictions]
    E --> P
    P --> Q[Codabench-format files]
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

## 8. Combined Optimization — Experiment E3

E3 combines the L2-normalized BERT/CLIP fusion and PCA128 embeddings
from E1 with the compact DIN architecture from E2. A fresh model was
trained using the same selected training data, seed and training settings.
The architecture retains five Dice activation modules and 3,746,050
trainable parameters. The best checkpoint was selected by validation AUC.

### Training History

| Epoch | Training Loss | Validation AUC |
|---:|---:|---:|
| 1 | 0.462986 | 0.728069 |
| 2 | 0.437787 | 0.737879 |
| 3 | 0.417398 | 0.735314 |

### Combined Results

- Validation AUC: 0.7378790202009805
- Validation LogLoss: 0.440657491976214
- Best epoch: 2
- Training time: 19.05 minutes
- Parameter reduction versus E0: 17.98%
- Absolute AUC improvement versus E0: +0.000552

E3 improves both validation metrics relative to E0, but does not exceed
E2 in AUC. It achieves the lowest observed LogLoss. The two optimizations
therefore do not produce an additive AUC improvement in this experiment.
The decline in validation AUC after epoch 2, despite decreasing training
loss, suggests possible overfitting, but does not establish its cause.

## 9. Experimental Results

All four experiments use the same selected training set
and the complete validation set.

| Experiment | Method | AUC | LogLoss | Training Time |
|---|---|---:|---:|---:|
| E0 | Baseline DIN | 0.737327 | 0.443154 | 19.30 min |
| E1 | L2 Fusion + PCA + DIN | 0.738105 | 0.441764 | 18.48 min |
| E2 | Optimized DIN + Dice | **0.739516** | 0.440721 | 18.84 min |
| E3 | L2 Fusion + PCA128 + Optimized DIN | 0.737879 | **0.440657** | 19.05 min |

### Best Performing Model

Experiment E2 achieved the highest validation AUC among the four
completed experiments and is the preferred model under the AUC criterion.
E3 achieved the lowest validation LogLoss. AUC measures ranking quality,
whereas LogLoss evaluates predicted probabilities. The two metrics need
not select the same model.

Compared with the baseline:

- Relative AUC improvement: 0.297%.
- Relative LogLoss reduction: 0.549%.
- Parameter reduction: 17.98%.

## 10. Test Predictions and Submission

Predictions were generated for all 343,025 test samples
for each completed experiment.

| Experiment | Predictions | Test Coverage | Missing Predictions |
|---|---:|---:|---:|
| E0 | 343,025 | 100% | 0 |
| E1 | 343,025 | 100% | 0 |
| E2 | 343,025 | 100% | 0 |
| E3 | 343,025 | 100% | 0 |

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
score was not obtained in the recorded experiments. Submission-format
files were prepared for all four experiments; this does not imply that
all four were submitted or scored. Notebook validation results are used
for the academic presentation, as permitted by the instructor.

Since test labels are unavailable, all reported AUC and
LogLoss values are validation metrics, not official test scores.

## 11. Technologies and Environment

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

## 12. Installation and Execution

Clone this repository:

```bash
git clone https://github.com/saadechchahbi-maker/MMCTR-Project.git
cd MMCTR-Project
```

Install the main dependencies:

```bash
pip install -r requirements.txt
```

Download the original MicroLens_1M_x2 dataset separately. The experiments
also use the official challenge implementation, pinned to commit
`0a61d58fd661fdd2a1a3e91c7d0d8321a8de4b20`.

```bash
git clone https://github.com/reczoo/WWW2025_MMCTR_Challenge.git
cd WWW2025_MMCTR_Challenge
git checkout 0a61d58fd661fdd2a1a3e91c7d0d8321a8de4b20
```

Use a compatible CUDA-enabled PyTorch installation when training on GPU.
Recreate the stratified training subset with seed 20242025, preserve the
original validation/test splits, and follow the configuration and execution
steps in the experimental notebook. The development notebook includes
session recovery steps and is not guaranteed to run end-to-end unchanged
outside the original Kaggle environment.

The experimental notebook uses Kaggle-specific paths and
saved experiment artifacts. These paths must be adapted
when running the project in another environment.

The final presentation notebook loads previously saved
results without retraining the models.

Some saved artifacts are currently stored in private Kaggle
datasets. Access to these artifacts is required to execute
the presentation notebook from scratch.

## 13. Repository Structure

```text
MMCTR-Project/
|-- README.md
|-- .gitignore
|-- requirements.txt
|-- MMCTR_Final_E0_E1_E2_E3.ipynb
|-- mmctr-final-project-E0-E1-E2-E3.ipynb
|-- archive/
|   |-- mmctr-task1-task2-.ipynb
|   |-- mmctr-final-project.ipynb
|-- data/
|-- figures/
|-- results/
```

### Notebooks

- [Final notebook — E0 to E3](MMCTR_Final_E0_E1_E2_E3.ipynb)
- [Final presentation notebook — E0 to E3](mmctr-final-project-E0-E1-E2-E3.ipynb)

Earlier notebooks are preserved in `archive/`. The final notebooks are
intended to document all four experiments and their available outputs.

### Saved Artifacts and Reproducibility

The original data and experiment backups are stored separately on Kaggle.
The E3 backup includes the checkpoint, configuration, metrics, training
history, figures and full test predictions. Its contents were verified
against SHA256 checksums, including the extracted submission archive.
All 54 checkpoint tensors matched the original model, and predictions
on a verification batch were identical after restoration.

### Final Result Figures

The following eight E3 comparison figures have been generated locally
and saved in the Kaggle backup. They are planned for upload to `figures/`:

| File | Description |
|---|---|
| `01_auc_comparison.png` | Validation AUC across E0–E3 |
| `02_logloss_comparison.png` | Validation LogLoss comparison |
| `03_parameters_comparison.png` | Trainable parameter counts |
| `04_training_time.png` | Training duration |
| `05_auc_evolution_E3.png` | E3 validation AUC by epoch |
| `06_train_loss_evolution_E3.png` | E3 training loss by epoch |
| `07_auc_gain_vs_baseline.png` | AUC gains relative to E0 |
| `08_logloss_reduction.png` | LogLoss reduction relative to E0 |

The final comparison CSV is available in the [results directory](results/comparison_E0_E1_E2_E3.csv).
## 14. Graphical Abstract

The graphical abstract below illustrates the complete MMCTR pipeline, including all four experiments (E0–E3), multimodal embedding optimization, DIN architecture optimization, and final evaluation results.

![Graphical Abstract](figures/graphical_abstract_E0_E1_E2_E3.png)

## 15. Video Presentation

A short presentation video of 3–6 minutes will explain:

- The project objectives.
- The dataset and preprocessing.
- The baseline DIN architecture.
- Task 1, Task 2 and their combination in E3.
- Experimental results and model comparison.
- Conclusions and limitations.

Status: To be added.

## 16. Limitations and Future Work

### Limitations

- Only 50% of the training dataset was used.
- Official test AUC scores were not obtained.
- Improvements were evaluated on the validation dataset.
- Statistical significance was not established.
- Multiple architectural changes were introduced together
  in E2, so their individual effects were not isolated.

### Future Work

- Investigate why combining the optimizations did not improve AUC beyond E2.
- Isolate the effects of Dice, layer widths and dropout.
- Evaluate performance using the complete training set.
- Investigate additional multimodal fusion strategies.
- Conduct repeated experiments with different random seeds.

## 17. Conclusion

The experimental results indicate that multimodal embedding
optimization and DIN architecture optimization can improve
validation performance for CTR prediction.

Experiment E2 achieved the best observed validation AUC (0.739516)
while reducing trainable parameters by 17.98%. E3 successfully combined
both optimization strategies and achieved the lowest observed validation
LogLoss (0.440657), but its AUC (0.737879) remained below E2. All four
experiments generated predictions for the entire test set. These findings
are validation results, not official competition test scores.

## 18. References

- [Official MMCTR Challenge Repository](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [MicroLens_1M_x2 Dataset](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)
- [FuxiCTR Framework](https://github.com/reczoo/FuxiCTR)
- [Deep Interest Network for Click-Through Rate Prediction](https://arxiv.org/abs/1706.06978)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [Codabench Competition](https://www.codabench.org/competitions/5372/#/participate-tab)

---

Academic Machine Learning Project — MMCTR Challenge
