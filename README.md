# Mushroom Classification (Edible vs. Poisonous)

This project builds and compares four supervised classification models on the UCI / Kaggle Mushroom dataset to predict whether a mushroom specimen is edible (`e`) or poisonous (`p`) from 22 categorical physical features.

I developed this study for my Data Mining coursework in Computer Engineering and cleaned up the notebook, charts, and data here so anyone can reproduce the results directly.

## Dataset

The dataset comes from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/73/mushroom) (also hosted on [Kaggle](https://www.kaggle.com/datasets/uciml/mushroom-classification)) and is included at `data/mushrooms.csv` (374 KB). It describes hypothetical samples corresponding to 23 species of gilled mushrooms in the *Agaricus* and *Lepiota* family.

- Total rows: 8,124
- Target column (`class`): `e` (edible: 4,208 rows, 51.8%) and `p` (poisonous: 3,916 rows, 48.2%)
- Features: 22 single-letter categorical columns describing physical traits:
  - Cap: `cap-shape`, `cap-surface`, `cap-color`, `bruises`
  - Odor: `odor`
  - Gills: `gill-attachment`, `gill-spacing`, `gill-size`, `gill-color`
  - Stalk: `stalk-shape`, `stalk-root`, `stalk-surface-above-ring`, `stalk-surface-below-ring`, `stalk-color-above-ring`, `stalk-color-below-ring`
  - Veil and ring: `veil-type`, `veil-color`, `ring-number`, `ring-type`
  - Spore and environment: `spore-print-color`, `population`, `habitat`

Two quirks worth noting in the raw data:
1. There are no `NaN` values, but `stalk-root` uses `?` to mark missing values in 2,480 rows (~30.5% of the dataset). In this pipeline, `?` is kept as its own category during encoding rather than dropped or imputed.
2. `veil-type` has the exact same value (`p`) in all 8,124 rows, so it adds zero predictive information.

## Preprocessing and Train/Test Split

All 23 columns are stored as single-character strings, so each column is converted to integers using `sklearn.preprocessing.LabelEncoder`. For the target column, `e` (edible) maps to `0` and `p` (poisonous) maps to `1`.

After encoding, the data is split into 80% training and 20% test sets using stratified sampling (`stratify=y`, `random_state=42`):

- Training set (80%): 6,499 samples (3,366 edible / 3,133 poisonous)
- Test set (20%): 1,625 samples (842 edible / 783 poisonous)

## Models Evaluated

All four models are trained on the 6,499 training samples and evaluated on the held-out 1,625 test samples:

- `DecisionTreeClassifier(random_state=42)` (Gini impurity)
- `RandomForestClassifier(n_estimators=100, random_state=42)`
- `GaussianNB()`
- `KNeighborsClassifier(n_neighbors=5)` (Euclidean distance)

## Results (Test Set, N = 1,625)

| Model | Accuracy | F1-score | Precision | Recall | Errors (FP / FN) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Decision Tree | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0 (0 / 0) |
| Random Forest | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0 (0 / 0) |
| K-Nearest Neighbors (k=5) | 0.9969 | 0.9968 | 0.9949 | 0.9987 | 5 (4 / 1) |
| Naive Bayes (GaussianNB) | 0.9286 | 0.9265 | 0.9195 | 0.9336 | 116 (64 / 52) |

![Confusion Matrices](figures/confusion_matrices.png)

![Model Performance and Top Features](figures/model_comparison_and_features.png)

## Discussion of Findings

1. **Why Decision Tree and Random Forest both hit `1.0000` (100%):** A 100% test score usually raises suspicion of data leakage or overfitting, so it is worth checking why it happens here. On the UCI Mushroom dataset, the biological rules separating edible and poisonous species are clean and noise-free. Just checking `odor` alone classifies **98.52%** of all 8,124 rows accurately. When combined with `gill-color` (importance `0.1145`), `spore-print-color` (`0.1068`), `gill-size` (`0.0986`), and `ring-type` (`0.0706`), the Decision Tree separates every sample in the dataset with a depth of only **7** and **20** leaves. Between the two, Random Forest is the safer choice on noisier real-world data because averaging 100 trees reduces variance compared to a single tree.
2. **KNN (`k=5`) reached `99.69%` accuracy** with 4 false positives and only 1 false negative out of 1,625 test samples (`0.9987` recall). Even with integer-coded categories, specimens of the same class sit close together in the 22-feature space.
3. **Gaussian Naive Bayes lagged behind at `92.86%` accuracy** and produced **52 false negatives** (poisonous mushrooms classified as edible) alongside 64 false positives. In a mushroom edibility problem, false negatives are the dangerous mistake: labeling an edible mushroom as poisonous wastes food, while labeling a poisonous mushroom as edible risks poisoning. Two factors hurt `GaussianNB` here:
   - Physical mushroom traits are strongly correlated (for example, foul odor often co-occurs with specific gill colors and spore prints), which violates Naive Bayes's conditional independence assumption.
   - `GaussianNB` models each integer-encoded category as a continuous Gaussian distribution, even though the codes (`0, 1, 2, ...`) have no numeric order.

## Notes and Possible Extensions

- **Encoding choice:** `LabelEncoder` works well for tree splits, where arbitrary integer ordering does not matter as much, but distance-based models (KNN) and Naive Bayes can behave differently under `OneHotEncoder` (or `CategoricalNB` / `BernoulliNB` for discrete features). Testing one-hot encoding is a good next step.
- **Ablation without `odor`:** Because `odor` dominates feature importance (`0.1937`), dropping `odor` and retraining would test how accurately the models can classify mushrooms from purely visual traits (like cap, gills, and stalk).

## Repository Structure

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

## Running Locally

```bash
git clone https://github.com/bilalkaplan/mushroom-classification-ml.git
cd mushroom-classification-ml
pip install -r requirements.txt
jupyter notebook mushroom_classification.ipynb
```

## Author

Bilal Kocakaplan — Computer Engineering  
MIT License ([LICENSE](LICENSE))
