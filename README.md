# Auto Insurance Claim Prediction

Predicting whether a car insurance customer will make a claim, from their personal, vehicle and policy details.

## Approach

[modeling/main.ipynb](modeling/main.ipynb) walks through the whole workflow:

1. **Cleaning:** remove duplicate rows, strip currency symbols and other characters from numeric columns, drop identifiers such as ID and date of birth
2. **Preprocessing pipeline:** scikit-learn `Pipeline` with imputation (`SimpleImputer`, `KNNImputer`), one-hot and ordinal encoding, and scaling
3. **Model comparison:** several classifiers compared with cross-validation, including **CatBoost**
4. **Experiment tracking:** runs logged with **MLflow**. Data and model files are versioned with **DVC**.

**Result:** about **0.78 cross-validation accuracy**. A log transform of skewed features was tested and didn't improve the score.

## Data

| File | Contents |
|---|---|
| `data/car_insurance_claim.csv` | Raw data |
| `data/X_train_cleaned.csv`, `data/y_train.csv` | Cleaned training features and labels |
| `data/test_data_clean*.csv` | Cleaned test sets |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook modeling/main.ipynb
```

## Tech

Python · pandas · scikit-learn · CatBoost · MLflow · DVC · seaborn

## Author

Nahom Temesgen Nadew · [GitHub](https://github.com/chapi1420) · [LinkedIn](https://www.linkedin.com/in/nahom-temesgen-nadew-8b504534b)
