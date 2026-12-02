
# Dataset — MicroLens_1M_x2

## 1. Dataset Overview

This project uses the MicroLens_1M_x2 dataset provided for the Multimodal CTR Prediction Challenge associated with WebConf 2025.

The dataset contains user-video interactions, historical user behavior, video metadata, and multimodal representations extracted from textual and visual content.

## 2. Official Data Sources

- [Download MicroLens_1M_x2](https://modelscope.cn/datasets/reczoo/MicroLens_1M_x2/files)
- [Official MMCTR Challenge Repository](https://github.com/reczoo/WWW2025_MMCTR_Challenge)
- [Codabench Competition](https://www.codabench.org/competitions/5372/)

## 3. Dataset Files

| File | Description | Number of rows |
|---|---|---:|
| train.parquet | Training interactions | 6,155,540 |
| valid.parquet | Validation interactions | 340,220 |
| test_unlabeled.parquet | Unlabeled test interactions | 343,025 |
| item_info.parquet | Video metadata and baseline embeddings | 91,718 |
| item_raw_feature.parquet | Textual and visual features | 91,717 |

The item information file includes an additional padding item with ID 0.

## 4. Dataset Structure

The expected local directory structure is:

```text
data/
├── README.md
└── MicroLens_1M_x2/
    ├── train.parquet
    ├── valid.parquet
    ├── test_unlabeled.parquet
    ├── item_info.parquet
    └── item_raw_feature.parquet
```

## 5. Interaction Features

| Feature | Data type | Description |
|---|---|---|
| user_id | Integer | Unique user identifier |
| item_id | Integer | Target video identifier |
| timestamp | Integer | Interaction timestamp |
| hist_seq | List of integers | Historical video interactions |
| hist_seq_ts | List of integers | Historical interaction timestamps |
| label | Integer | Binary prediction target |
| likes_level | Integer | Discretized popularity based on likes |
| views_level | Integer | Discretized popularity based on views |

The prediction target is binary:

- 0: Negative interaction.
- 1: Positive interaction.

## 6. Multimodal Features

| Feature | Dimensions | Description |
|---|---:|---|
| txt_emb_BERT | 768 | Textual representation |
| img_emb_CLIPRN50 | 1024 | Visual representation |
| item_emb_d128 | 128 | Baseline multimodal representation |
| item_tags | 5 | Video category tags in item_info |

For Task 1, textual and visual embeddings are independently L2-normalized, concatenated into a 1792-dimensional representation, and reduced to 128 dimensions using PCA.

The PCA model is fitted on 70,995 unique target items from the selected training subset.

The resulting representation retains approximately 80.67% of the explained variance.

## 7. Experimental Data Usage

| Dataset | Available samples | Used samples | Usage |
|---|---:|---:|---:|
| Training | 6,155,540 | 3,077,770 | 50% |
| Validation | 340,220 | 340,220 | 100% |
| Test | 343,025 | 343,025 | 100% |

A stratified sampling strategy was used to preserve the training label distribution.

### Training Label Distribution

| Label | Samples | Percentage |
|---|---:|---:|
| Negative (0) | 2,462,216 | 80% |
| Positive (1) | 615,554 | 20% |
| Total | 3,077,770 | 100% |

Random seed: 20242025.

## 8. Generated Data Files

The following files were generated during the experiments:

- train_50.parquet: Stratified 50% training subset.
- item_info_task1_l2_pca128.parquet: Optimized multimodal item representations.
- pca_train_item_ids.npy: Item identifiers used to fit PCA.

These files are generated or restored through the project notebooks and associated Kaggle backups.

## 9. Data Preparation Instructions

1. Download the official MicroLens_1M_x2 dataset.
2. Extract the downloaded archive.
3. Upload the extracted files as a Kaggle dataset.
4. Attach the dataset to the training notebook.
5. Update the dataset paths if necessary.
6. Generate the stratified training subset.
7. Execute the multimodal feature preparation and model training stages.

The final results notebook uses saved experimental artifacts from the Kaggle backups. These private backups are not automatically accessible to external GitHub users.

## 10. Test Set and Evaluation

All three completed experiments (E0, E1, and E2) generated predictions for the entire test set of 343,025 interactions.

The test labels are not publicly available. Therefore, the reported AUC and LogLoss scores are calculated using the complete validation set.

An official Codabench test score was not obtained.

## 11. Data Availability

The original datasets and large generated artifacts are not included directly in this GitHub repository.

Please use the official download links and follow the original dataset usage and licensing conditions.

The notebooks provide the experimental methodology, source code, and recorded results.
