# Credit Card Fraud Detection

An end-to-end Machine Learning project focused on detecting fraudulent credit card transactions using supervised learning, anomaly detection, and model evaluation techniques.

The objective is to build, evaluate, and compare different machine learning algorithms to identify fraudulent transactions while addressing the challenges of highly imbalanced datasets.

## Project Overview

Credit card fraud detection is a challenging classification problem due to the significant imbalance between legitimate and fraudulent transactions.

In this project, multiple machine learning algorithms are implemented and evaluated to identify fraudulent transactions effectively. The focus is not only on predictive performance but also on minimizing false negatives while maintaining a reasonable false positive rate.

**Key Objectives:**
- Explore and analyze real-world credit card transaction data.
- Handle highly imbalanced classification data.
- Develop and compare multiple machine learning models.
- Optimize classification thresholds.
- Evaluate models using fraud-focused performance metrics.
- Explore advanced anomaly detection and deep learning approaches.

## Dataset

**Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The dataset contains transactions made by European cardholders in September 2013.

| Attribute | Description |
|---|---|
| Total transactions | 284,807 |
| Fraudulent transactions | 492 |
| Legitimate transactions | 284,315 |
| Fraud ratio | Approximately 0.172% |
| Features | 30 |
| Target variable | Class |

**Target variable:**
- `0` – Legitimate transaction
- `1` – Fraudulent transaction

Most features (`V1`–`V28`) are PCA-transformed features. `Time` and `Amount` are the two non-transformed input features.

## Tech Stack

- Python
- Pandas & NumPy
- Scikit-learn
- XGBoost
- Matplotlib & Seaborn
- KaggleHub
- Jupyter Notebook

## Implemented Models

The following supervised machine learning algorithms have been implemented:

| Model | Status |
|---|---|
| Logistic Regression | ✅ Completed |
| Random Forest | ✅ Completed |
| XGBoost | ✅ Completed |
| LightGBM | ✅ Completed |
| CatBoost | ⬜ Planned |
| Support Vector Machine (SVM) | ⬜ Planned |
| Isolation Forest | ⬜ Planned |
| Autoencoder (Deep Learning) | ⬜ Planned |

## Methodology

The project follows a structured machine learning workflow:

1. **Data Acquisition:** Downloading the dataset using KaggleHub.
2. **Exploratory Data Analysis:** Investigating distributions, correlations, class imbalance, and transaction patterns.
3. **Data Preprocessing:** Preparing features and applying appropriate transformations.
4. **Model Development:** Training Logistic Regression, Random Forest, and XGBoost models.
5. **Model Evaluation:** Comparing model performance using classification metrics.
6. **Model Optimization:** Exploring hyperparameter tuning and classification threshold optimization.

## Evaluation Metrics

Since the dataset is highly imbalanced, accuracy alone is not a reliable performance indicator.

The following metrics are used to evaluate model performance:

- **Precision:** How many transactions predicted as fraudulent are actually fraudulent?
- **Recall:** How many actual fraudulent transactions are successfully detected?
- **F1-Score:** Harmonic mean of precision and recall.
- **ROC-AUC:** Ability to distinguish between fraudulent and legitimate transactions.
- **PR-AUC:** Precision-recall performance, particularly important for imbalanced datasets.
- **Confusion Matrix:** Distribution of true positives, false positives, true negatives, and false negatives.

## Project Roadmap

The project is continuously evolving. Planned improvements include:

- [x] Dataset acquisition and initial exploration
- [x] Logistic Regression implementation
- [x] Random Forest implementation
- [x] XGBoost implementation
- [ ] Advanced exploratory data analysis
- [ ] Class imbalance handling (SMOTE and class weighting)
- [ ] LightGBM and CatBoost implementation
- [ ] Isolation Forest for anomaly detection
- [ ] Autoencoder-based anomaly detection
- [ ] Hyperparameter optimization with Optuna
- [ ] Classification threshold optimization
- [ ] SHAP-based model explainability
- [ ] Cross-validation and robust model evaluation
- [ ] Model comparison and benchmarking
- [ ] Experiment tracking with MLflow
- [ ] Final model selection and documentation

## Repository Structure

```text
fraud-detection/
│
├── logistic-regression/
│   ├── main.ipynb
|
├── random-forest/
│   ├── main.ipynb
│   
├── XGBoost/
│   ├── main.ipynb
│
├── requirements.txt
├── .gitignore
└── README.md
```

*Note: The repository structure represents the planned organization and may evolve as development progresses.*

## Installation & Usage

Clone the repository:

```bash
git clone https://github.com/efeozkesici/fraud-detection.git

cd fraud-detection
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the dataset:

```python
import kagglehub

dataset_path = kagglehub.dataset_download(
    "mlg-ulb/creditcardfraud"
)

print("Dataset location:", dataset_path)
```

Open the Jupyter notebooks and run the experiments.

## Future Improvements

Future development will focus on advanced anomaly detection techniques, explainable AI, model optimization, and robust evaluation strategies.

The ultimate goal is to identify a reliable fraud detection model that balances fraud detection performance, false positive rates, and computational efficiency.

## License & Dataset Attribution

The dataset is provided by the [Machine Learning Group – ULB](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) through Kaggle. Please refer to the original dataset page for its licensing and usage conditions.

---

**Project Status:** Active Development

**Author:** Efe Ali Özkesici

*Built as an ongoing Machine Learning portfolio project.*