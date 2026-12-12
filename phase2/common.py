from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from student_project import load_data

DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "student-mat.csv"

def load_features(path=DATA_PATH):
    """Return (features DataFrame, target array) from the FULL dataset."""
    table = load_data(path=path).dropna(subset=["G3"])
    target = (table["G3"] < 10).astype(int).to_numpy()
    features = table.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    return features, target

def build_preprocessor(features):
    number_columns = features.select_dtypes(include=["number"]).columns.tolist()
    text_columns = features.columns.difference(number_columns, sort=False).tolist()
    number_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", MinMaxScaler()),
    ])
    text_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("number", number_pipeline, number_columns),
        ("text", text_pipeline, text_columns),
    ])

def forest_scores(forest, features):
    """Return the fraction of trees voting at-risk for each row."""
    all_votes = np.column_stack([tree.predict(features) for tree in forest.trees])
    return np.mean(all_votes == 1, axis=1)

def print_scores(name, target, predictions, scores):
    """Print the scores for a model."""
    f1 = f1_score(target, predictions)
    roc_auc = roc_auc_score(target, scores)
    print(f"{name}: F1={f1:.4f}, ROC AUC={roc_auc:.4f}")
