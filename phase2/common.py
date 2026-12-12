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

def best_threshold(target, scores):
    """Return the score threshold that maximizes F1 on the given (training) data."""
    thresholds = np.linspace(0.05, 0.95, 91)
    f1s = [f1_score(target, scores >= threshold, zero_division=0) for threshold in thresholds]
    return thresholds[int(np.argmax(f1s))]

def summarize_runs(runs):
    """Print mean/std F1 and ROC AUC for each model over repeated runs.
    Returns the same numbers as markdown table lines."""
    lines = ["| Model | F1 mean | F1 std | ROC AUC mean | ROC AUC std |",
             "|---|---|---|---|---|"]
    for name in runs[0]:
        f1s = np.array([run[name][0] for run in runs])
        aucs = np.array([run[name][1] for run in runs])
        print(f"{name}: F1={f1s.mean():.4f} (std {f1s.std():.4f}), "
              f"ROC AUC={aucs.mean():.4f} (std {aucs.std():.4f})")
        lines.append(f"| {name} | {f1s.mean():.4f} | {f1s.std():.4f} | "
                     f"{aucs.mean():.4f} | {aucs.std():.4f} |")
    return lines

def compare_pairs(runs, pairs):
    """Print paired (model - baseline) differences over the same splits.
    Returns the same numbers as markdown table lines."""
    lines = ["| Comparison | Mean dF1 | F1 wins | Mean dAUC | AUC wins |",
             "|---|---|---|---|---|"]
    for name, baseline_name in pairs:
        f1_diffs = np.array([run[name][0] - run[baseline_name][0] for run in runs])
        auc_diffs = np.array([run[name][1] - run[baseline_name][1] for run in runs])
        print(f"{name} - {baseline_name}: "
              f"dF1={f1_diffs.mean():+.4f} (std {f1_diffs.std():.4f}, wins {(f1_diffs > 0).sum()}/{len(runs)}), "
              f"dAUC={auc_diffs.mean():+.4f} (std {auc_diffs.std():.4f}, wins {(auc_diffs > 0).sum()}/{len(runs)})")
        lines.append(f"| {name} - {baseline_name} | {f1_diffs.mean():+.4f} | "
                     f"{(f1_diffs > 0).sum()}/{len(runs)} | {auc_diffs.mean():+.4f} | "
                     f"{(auc_diffs > 0).sum()}/{len(runs)} |")
    return lines

def print_scores(name, target, predictions, scores):
    """Print the scores for a model."""
    f1 = f1_score(target, predictions)
    roc_auc = roc_auc_score(target, scores)
    print(f"{name}: F1={f1:.4f}, ROC AUC={roc_auc:.4f}")
