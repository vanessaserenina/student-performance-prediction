# 🎓 Student Academic Performance Prediction

**Compare two classifiers that predict whether a student will pass a Portuguese language course.**

[Run the notebook](#-getting-started) · [Model results](#-model-performance) · [Dataset and labels](#-dataset)

## Workflow

The notebook labels grades of 13/20 or above as a pass, prepares demographic and school features, and makes a stratified train/test split. It tunes a Random Forest and a multilayer perceptron with cross-validation, then compares them on the held-out split.

## Example walkthrough

Start with **F1** in the results table. The multilayer perceptron scored **93.79%** on the held-out split and the Random Forest scored **92.20%**. On five-fold cross-validation, the Random Forest had the higher F1. Read both rows when comparing the models.

## 📊 Model Performance

| Metric | Random Forest | ANN (MLP) |
|---|---|---|
| Accuracy | 91.54% | 93.08% |
| Precision | 98.48% | 97.14% |
| Recall | 86.67% | 90.67% |
| F1-Score | 92.20% | 93.79% |
| ROC-AUC | 98.21% | 98.57% |
| CV F1-Score (5-fold) | 92.18% | 86.82% |

> **Pass/Fail threshold**: Grade ≥ 13 out of 20 = Pass. Grade < 13 = Fail.

---

## 📁 Project Structure

```
student-performance-prediction/
├── student_performance_prediction.ipynb   # Main notebook (full ML pipeline)
├── student-por.csv                        # Dataset (UCI Student Performance)
└── README.md
```

---

## 🗃️ Dataset

This project uses the **Student Performance Dataset** from the UCI Machine Learning Repository.

> Cortez, P. (2008). *Student Performance* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T

The dataset contains records of **649 students** from two Portuguese secondary schools (Gabriel Pereira and Mousinho da Silveira), enrolled in Portuguese language courses. It has **33 attributes** covering:

- **Demographic** — age, sex, address
- **Family** — family size, parental education and jobs, parental cohabitation
- **School** — study time, past failures, extra support, travel time
- **Lifestyle** — alcohol consumption, free time, social activities, health, absences
- **Grades** — G1 (1st period), G2 (2nd period), G3 (final, target variable)

---

## 🧠 ML Pipeline

The project follows a structured 8-stage pipeline:

1. **Exploratory Data Analysis (EDA)** — distribution analysis, statistical summaries, target variable analysis
2. **Data Preprocessing** — binary target encoding (Pass/Fail), one-hot encoding of categorical variables, data type normalization
3. **Feature Selection** — Pearson correlation filtering (threshold = 0.1), multicollinearity removal (threshold = 0.85); reduced from 41 to **20 final features**
4. **Data Partitioning** — 80/20 train-test split with stratified sampling (`random_state=42`)
5. **Feature Scaling** — StandardScaler applied to continuous numerical features (fit on train, transform on test)
6. **Model Training** — Random Forest and ANN/MLP wrapped in scikit-learn Pipelines
7. **Hyperparameter Tuning** — GridSearchCV with 5-fold Stratified Cross-Validation, optimizing F1-score
8. **Model Evaluation** — accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, ROC curves

---

## 🔑 Selected Features (20)

After correlation filtering and multicollinearity removal, the final feature set is:

`G2, failures, higher_yes, Medu, studytime, school_MS, Dalc, Fedu, Walc, address_U, absences, Fjob_teacher, internet_yes, reason_reputation, health, traveltime, sex_M, Mjob_teacher, guardian_other, reason_other`

> G2 (2nd period grade) was the strongest predictor with a correlation of 0.741, followed by G1 at 0.726. G1 was dropped due to high collinearity with G2 (r > 0.85).

---

## 🤖 Model Details

### Random Forest
- Ensemble of decision trees with bootstrap sampling
- Configured with `class_weight='balanced'` to handle class imbalance
- **Best hyperparameters**: `n_estimators=50`, `max_depth=15`, `min_samples_split=2`, `min_samples_leaf=2`

### Artificial Neural Network (MLP)
- Feedforward neural network with configurable hidden layers
- `early_stopping=True` to prevent overfitting
- **Best hyperparameters**: `hidden_layer_sizes=(100, 50)`, `activation='relu'`, `alpha=0.001`, `learning_rate='constant'`, `max_iter=500`

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn jupyter
```

### Run the Notebook

```bash
jupyter notebook student_performance_prediction.ipynb
```

Make sure `student-por.csv` is in the same directory as the notebook.

---

## 📦 Dependencies

| Package | Purpose |
|---|---|
| `pandas` | Data manipulation and preprocessing |
| `numpy` | Numerical operations |
| `scikit-learn` | ML algorithms, preprocessing, evaluation |
| `matplotlib` | Plotting and visualizations |
| `seaborn` | Statistical data visualization |
| `imbalanced-learn` | Handling class imbalance |

---

## 📚 Reference

Cortez, P. (2008). Student Performance [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5TG7T
