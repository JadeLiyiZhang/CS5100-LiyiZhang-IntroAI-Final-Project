# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    if path is None:
        # this file lives in student_project/, so the repo root is one level up
        root = Path(__file__).resolve().parent.parent
        # list of candidate paths to check
        candidates = [
            root / "student-mat-mini.csv",
            root / "datasets" / "student-mat-mini.csv",
            root / "datasets" / "student-mat.csv",
            root / "student-mat.csv",
        ]
        for candidate in candidates:
            # check if the candidate path exists
            if candidate.exists():
                path = candidate
                break
        else:
            raise FileNotFoundError("No student dataset found in the repository.")
        
    path = Path(path)
    with path.open() as file:
        line = file.readline()
    # the full UCI file is ';'-separated, the mini file is ','-separated
    if line.count(";") > line.count(","):
        return pd.read_csv(path, sep=";")
    else:
        return pd.read_csv(path, sep=",")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    dataset = load_data()
    return {
        "mean_G3": dataset["G3"].mean(),
        "median_absences": dataset["absences"].median(),
    }


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """
    return load_data().corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    table = df.copy()
    # build the label before G3 is dropped
    target = (table["G3"] < 10).astype(int)

    # G1/G2/G3 would leak the answer; the mini CSV also ships its own at_risk,
    # so drop it and rebuild it from G3 to keep the label consistent
    to_drop = []
    for name in ["G1", "G2", "G3", "at_risk"]:
        if name in table.columns:
            to_drop.append(name)
    table = table.drop(columns=to_drop)

    text_columns = list(table.select_dtypes(include=["object", "category"]).columns)

    for name in table.columns:
        if name in text_columns:
            # categorical: fill gaps with the most frequent value
            most_frequent = table[name].mode(dropna=True)
            if len(most_frequent) > 0:
                fill_value = most_frequent.iloc[0]
            else:
                fill_value = "missing"
            table[name] = table[name].fillna(fill_value).astype(str)
        else:
            # numeric: fill gaps with the median
            table[name] = pd.to_numeric(table[name], errors="coerce")
            mid = table[name].median()
            if pd.isna(mid):
                mid = 0.0
            table[name] = table[name].fillna(mid)
    if len(text_columns) > 0:
        table = pd.get_dummies(table, columns=text_columns)
    
    # get_dummies returns bool columns; min-max scaling needs real numbers
    table = table.astype(float)
    for name in table.columns:
        low, high = table[name].min(), table[name].max()
        if pd.isna(low) or pd.isna(high) or low == high:
            # avoid division by zero
            table[name] = 0.0
        else:
            scale = (table[name] - low) / (high - low)
            table[name] = scale.clip(0.0, 1.0)
    table["at_risk"] = target.to_numpy()

    return table

            
# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import MinMaxScaler

    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)
    Y_train = np.asarray(y_train).ravel()
    # X_train is already preprocessed, so just rescale whatever columns we get;
    # names may be strings or 0..n when tests pass a numpy array
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", MinMaxScaler(), list(X_train.columns))],
        remainder="drop")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    model = Pipeline(steps=[("preprocessor", preprocessor), ("classifier", GradientBoostingClassifier(random_state=42))])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    model.fit(X_train, Y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None
        self.allowed_cols = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""
        x = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.tree = self._grow_tree(x, y, depth=0)
        return self
    
    def _gini_index(self, y):
        """Calculate the Gini index for a set of labels"""
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        counts = counts[counts > 0]
        p = counts / len(y)
        return 1.0 - np.sum(p**2)
    
    def _most_common_label(self, y):
        """Return the most common label in a set of labels"""
        if len(y) == 0:
            return 0
        return int(np.argmax(np.bincount(y)))
    
    def _best_split(self, x, y):
        """Find the best split for a set of features and labels"""
        total = len(y)
        initial_impurity = self._gini_index(y)
        best_drop = 0.0
        best_split = None

        if self.allowed_cols is None:
            columns_to_consider = range(x.shape[1])
        else:
            columns_to_consider = self.allowed_cols
        
        for column in columns_to_consider:
            order = np.argsort(x[:, column], kind="mergesort")
            sorted_values = x[order, column]
            sorted_y = y[order]
            
            # a split is only possible where the sorted values actually change
            changes = np.flatnonzero(sorted_values[:-1] != sorted_values[1:])
            for i in changes:
                node_left = i + 1
                node_right = total - node_left
                left_part = sorted_y[:node_left]
                right_part = sorted_y[node_left:]

                # impurity after the split, weighted by how many rows go each way
                weighted = (node_left / total) * self._gini_index(left_part) + (node_right / total) * self._gini_index(right_part)
                drop = initial_impurity - weighted
                if drop > best_drop:
                    best_drop = drop
                    cutoff = (sorted_values[i] + sorted_values[i + 1]) / 2.0
                    best_split = (column, cutoff)

        return best_split
    
    def _grow_tree(self, x, y, depth=0):
        """Recursively split until a stopping rule is hit, then return a leaf."""
        label = self._most_common_label(y)
        # stop if: one sample left, node already pure, or max depth reached
        if len(y) <= 1:
            return {"label": label}
        if len(np.unique(y)) == 1:
            return {"label": label}
        if self.max_depth is not None and depth >= self.max_depth:
            return {"label": label}
        split = self._best_split(x, y)
        if split is None:
            return {"label": label}
        col, cutoff = split
        goes_left = x[:, col] <= cutoff
        left_node = self._grow_tree(x[goes_left], y[goes_left], depth + 1)
        right_node = self._grow_tree(x[~goes_left], y[~goes_left], depth + 1)
        return {"col": col, "cutoff": cutoff, "left": left_node, "right": right_node}

    def _classify(self, row):
        node = self.tree
        while "label" not in node:
            if row[node["col"]] <= node["cutoff"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["label"]
        
    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        if self.tree is None:
            raise RuntimeError("call fit() before predict()")
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        results = []
        for row in X:
            results.append(self._classify(row))
        return np.array(results, dtype=int)

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        n_rows = X.shape[0]
        n_cols = X.shape[1]
        if self.sample_size is None:
            draw_count = n_rows
        else:
            draw_count = int(self.sample_size)
        columns_per_tree = int(np.sqrt(n_cols))
        if columns_per_tree < 1:
            columns_per_tree = 1
        rng = np.random.RandomState(self.random_state)
        self.trees = []
        for _ in range(self.n_estimators):
            # bootstrap: sample rows with replacement
            picked_rows = rng.choice(n_rows, size=draw_count, replace=True)
            picked_cols = rng.choice(n_cols, size=columns_per_tree, replace=False)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.allowed_cols = picked_cols
            tree.fit(X[picked_rows], y[picked_rows])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Student: implement majority-vote across self.trees"""
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        # one column per tree, one row per sample
        all_votes = np.column_stack([tree.predict(X) for tree in self.trees])
        final = []
        for votes in all_votes:
            winner = Counter(votes.tolist()).most_common(1)[0][0]
            final.append(winner)
        return np.array(final)