# Mushroom Classification (Edible vs. Poisonous)

Machine learning classification project that predicts whether a mushroom is **edible** or **poisonous** from 22 categorical physical attributes using the UCI / Kaggle Mushroom dataset.

## Overview

Four supervised learning algorithms are trained and evaluated on a stratified 80/20 split of 8,124 mushroom specimens:

- **Decision Tree** (`DecisionTreeClassifier`)
- **Random Forest** (`RandomForestClassifier`, 100 estimators)
- **Gaussian Naive Bayes** (`GaussianNB`)
- **K-Nearest Neighbors** (`KNeighborsClassifier`, `k = 5`)

## Dataset

- **Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/73/mushroom) / [Kaggle Mushroom Classification](https://www.kaggle.com/datasets/uciml/mushroom-classification)
- **Samples:** 8,124 rows (`4,208` edible / `51.8%`, `3,916` poisonous / `48.2%`)
- **Features:** 22 categorical morphological features (`cap-shape`, `odor`, `gill-size`, `gill-color`, `spore-print-color`, `habitat`, etc.)
- **Split:** Stratified 80% training (`6,499`) / 20% test (`1,625`), `random_state = 42`
- **Included locally:** `data/mushrooms.csv` is included in this repository so the notebook runs out of the box.

## Results (Test Set, N = 1,625)

| Model | Accuracy | F1-score | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: |
| **Decision Tree** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **Random Forest** | **1.0000** | **1.0000** | **1.0000** | **1.0000** |
| **K-Nearest Neighbors (k=5)** | 0.9969 | 0.9968 | 0.9949 | 0.9987 |
| **Naive Bayes (GaussianNB)** | 0.9286 | 0.9265 | 0.9195 | 0.9336 |

### Key Takeaways

- **Decision Tree** and **Random Forest** both reached **100% accuracy** with zero false negatives on the held-out test set. Features such as `odor`, `gill-size`, `gill-color`, and `spore-print-color` provide strong deterministic separation (a single compact decision tree of depth 7 separates the classes completely). Random Forest is preferred in practice for better variance control.
- **KNN (k=5)** closely followed at **99.69% accuracy** (4 false positives, 1 false negative).
- **Gaussian Naive Bayes** dropped to **92.86% accuracy** with **52 false negatives** (poisonous mushrooms misclassified as edible), because the conditional independence assumption does not hold across correlated physical traits.

### Visualizations

![Confusion Matrices](figures/confusion_matrices.png)

![Model Performance and Top Features](figures/model_comparison_and_features.png)

## Project Structure

```text
mushroom-classification-ml/
├── data/
│   └── mushrooms.csv
├── figures/
│   ├── confusion_matrices.png
│   └── model_comparison_and_features.png
├── mushroom_classification.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Getting Started

```bash
git clone https://github.com/bilalkaplan/mushroom-classification-ml.git
cd mushroom-classification-ml
pip install -r requirements.txt
jupyter notebook mushroom_classification.ipynb
```

## Author

**Bilal Kocakaplan** — Computer Engineering  
License: [MIT](LICENSE)
