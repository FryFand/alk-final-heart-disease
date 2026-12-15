
"""tools.py - our data and our helper functions (used by app.py AND keras_part.ipynb).

The raw file is processed.cleveland.data from the UCI Machine Learning Repository (Heart Disease, Cleveland):
303 patients, 14 columns, NO column names, "?" for missing values, numbers for categories.
The meaning of every column and every code is in data/heart-disease.names.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
RAW_FILE = HERE / "data" / "processed.cleveland.data"
CLEAN_FILE = HERE / "data" / "heart_clean.csv"

# The 14 columns in the order of the raw file (heart-disease.names, "Only 14 used").
COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
           "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num"]

# Readable names for the columns (for charts and the website).
LABELS = {
    "age": "age (years)",
    "trestbps": "resting blood pressure (mm Hg)",
    "chol": "cholesterol (mg/dl)",
    "thalach": "maximum heart rate in the exercise test",
    "oldpeak": "ST depression in the exercise test (oldpeak)",
    "ca": "major vessels coloured by fluoroscopy (0-3)",
}

# The codes of the categories, copied from heart-disease.names.
CODES = {
    "sex": {0: "female", 1: "male"},
    "cp": {1: "typical angina", 2: "atypical angina", 3: "non-anginal pain", 4: "asymptomatic"},
    "fbs": {0: "no", 1: "yes"},                                   # fasting blood sugar > 120 mg/dl
    "restecg": {0: "normal", 1: "ST-T abnormality", 2: "left ventricular hypertrophy"},
    "exang": {0: "no", 1: "yes"},                                 # chest pain during the exercise test
    "slope": {1: "upsloping", 2: "flat", 3: "downsloping"},
    "thal": {3: "normal", 6: "fixed defect", 7: "reversible defect"},
}

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
TARGET = "disease"                     # "no" / "yes"


def read_raw():
    """The raw file exactly as it is, only with the column names added (to show it on the website)."""
    return pd.read_csv(RAW_FILE, header=None, names=COLUMNS, dtype=str)


def cleaning_summary():
    """Show how many patients and missing values we have before and after cleaning."""
    raw = pd.read_csv(RAW_FILE, header=None, names=COLUMNS, na_values="?")
    clean = load_data()

    return {
        "original": len(raw),
        "missing_ca": int(raw["ca"].isna().sum()),
        "missing_thal": int(raw["thal"].isna().sum()),
        "removed": len(raw) - len(clean),
        "clean": len(clean),
    }


def load_data():
    """Read the raw data, clean it, return one clean table (a DataFrame), one row per patient."""
    # 1. Read: no header row in the file -> we give the names; "?" = a missing value -> NaN.
    data = pd.read_csv(RAW_FILE, header=None, names=COLUMNS, na_values="?")

    # 2. Duplicates: the same patient twice would be counted twice (there are none, but we check).
    data = data.drop_duplicates()

    # 3. Missing values: 4 patients have no "ca" and 2 have no "thal" (6 of 303 = 2%).
    #    Too few to guess them -> we drop these 6 rows (filling them would invent data).
    data = data.dropna(subset=["ca", "thal"])

    # 4. Impossible values: blood pressure, cholesterol and heart rate must be > 0, age between 18 and 100.
    data = data[(data["trestbps"] > 0) & (data["chol"] > 0) & (data["thalach"] > 0) & data["age"].between(18, 100)]

    # 5. Types: everything was read as decimals (63.0) -> whole numbers where the column is a count or a code.
    for column in ["age", "trestbps", "chol", "thalach", "ca", "num"] + CATEGORICAL:
        data[column] = data[column].astype(int)

    # 6. Numbers -> readable categories (1 -> "typical angina", ...), from heart-disease.names.
    for column, codes in CODES.items():
        data[column] = data[column].map(codes)

    # 7. The target: num 0 = no disease, 1-4 = disease (different severity) -> "no" / "yes".
    data[TARGET] = np.where(data["num"] > 0, "yes", "no")
    data["sick"] = (data["num"] > 0).astype(int)              # the same as 0/1, for the models

    return data.reset_index(drop=True)


def save_clean(path=CLEAN_FILE):
    """Save the clean table as CSV (data/heart_clean.csv) - so anybody can open it in Excel."""
    data = load_data()
    data.to_csv(path, index=False)
    return path


def make_features(data):
    """Model inputs: the numeric columns + one 0/1 column per category (dummy variables, as in class).

    drop_first=True: for a category with k values we keep k-1 columns (the first value = all zeros).
    Returns X (DataFrame of numbers) and y (0 = healthy, 1 = sick).
    """
    X = pd.get_dummies(data[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True, dtype=float)
    y = data["sick"]
    return X, y


def split(data, test_size=0.25, random_state=0):
    """The ONE train/test split of the project (app.py and keras_part.ipynb use the same).

    stratify=y: the share of sick patients is the same in the training and the test part (about 46%).
    """
    X, y = make_features(data)
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def train_models(X_train, y_train):
    """Train all our models on the TRAINING part only. Returns a dict name -> fitted model.

    "with scaling" = StandardScaler first (every column: mean 0, std 1, learned on the training data only).
    GridSearchCV tries 7 values of C (how strongly the logistic regression is held back) with 5-fold
    cross-validation and keeps the best by log loss: it rewards probabilities that are honest (70% sure = right 7 times in 10),
    which matters because we move the threshold.
    """
    from sklearn.dummy import DummyClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    grid = GridSearchCV(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                        {"logisticregression__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]}, cv=5, scoring="neg_log_loss")
    models = {
        "Baseline (always 'healthy')": DummyClassifier(strategy="most_frequent"),
        "Logistic regression (GridSearchCV)": grid,
        "Logistic regression, no scaling": LogisticRegression(max_iter=5000),
        "SVM, with scaling": make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)),
        "SVM, no scaling": SVC(probability=True, random_state=0),
        "MLP, with scaling": make_pipeline(StandardScaler(),
                                           MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0)),
    }
    for model in models.values():
        model.fit(X_train, y_train)
    return models


def choose_threshold(model, X_train, y_train, min_recall=0.9):
    """The HIGHEST threshold that still finds at least `min_recall` of the sick patients - chosen on the TRAINING data.

    We do not look at the test patients to choose it: cross_val_predict gives every training patient a probability
    from a model that did not see this patient (5 folds). Then the test part checks the choice honestly.
    """
    from sklearn.base import clone
    from sklearn.model_selection import cross_val_predict

    probability = cross_val_predict(clone(model), X_train, y_train, cv=5, method="predict_proba")[:, 1]
    for threshold in np.round(np.arange(0.95, 0.04, -0.05), 2):            # from strict to lenient
        if threshold_report(y_train, probability, threshold)["recall"] >= min_recall:
            return float(threshold)
    return 0.05


def threshold_report(y_true, probability, threshold):
    """The confusion matrix and the metrics when we say "sick" for probability >= threshold.

    Returns a dict: tn, fp, fn, tp (counts), accuracy, precision, recall (= sensitivity), specificity.
    """
    y_true = np.asarray(y_true)
    predicted = (np.asarray(probability) >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "accuracy": (tp + tn) / len(y_true),
        "precision": tp / (tp + fp) if tp + fp else float("nan"),   # of the patients we call sick, how many are sick
        "recall": tp / (tp + fn) if tp + fn else float("nan"),      # of the sick patients, how many we find
        "specificity": tn / (tn + fp) if tn + fp else float("nan"), # of the healthy patients, how many we call healthy
    }


if __name__ == "__main__":
    print(save_clean(), "written")
