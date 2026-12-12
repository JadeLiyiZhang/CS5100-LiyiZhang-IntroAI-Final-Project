import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from student_project.student_project import RandomForest, train_gb_pipeline

from .common import build_preprocessor, forest_scores, load_features, print_scores


RANDOM_STATE = 42

#----------------Experiment 1: Feature Selection-------------------------------------------------------------
def run_feature_selection(train_features, test_features, train_target, test_target):
    """Run feature selection experiment. 
    Choose the best subset of features based on training-set cross-validation 
    and score on the test set."""
    print("\nExperiment 1: Feature selection")
    # Build a pipeline that preprocesses the features, selects the best subset, and trains a gradient boosting model.
    model = Pipeline([
        ("preprocessor", build_preprocessor(train_features)),
        ("selector", SelectKBest(score_func=f_classif)),
        ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
    ])
    # The full dataset has 30 raw features. Each fold retains at least 20
    # encoded features, so all three candidate values are valid.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(model, {"selector__k": [5, 10, 20]}, scoring="f1", cv=folds)
    search.fit(train_features, train_target)
    selected_model = search.best_estimator_
    encoded_names = selected_model.named_steps["preprocessor"].get_feature_names_out()
    selected_names = encoded_names[selected_model.named_steps["selector"].get_support()]
    print(f"Selected {len(selected_names)} of {len(encoded_names)} encoded features")
    print(", ".join(selected_names))
    print_scores(
        "Gradient Boosting with feature selection", test_target,
        selected_model.predict(test_features),
        selected_model.predict_proba(test_features)[:, 1],
    )

#----------------Experiment 2: Stacking and Baseline Models-------------------------------------------------------------
def score_base_models(train_features, train_target, evaluation_features):
    """Score the three base models on the evaluation set."""
    preprocessor = build_preprocessor(train_features)
    train_table = preprocessor.fit_transform(train_features)
    evaluation_table = preprocessor.transform(evaluation_features)
    # Train the three base models.
    forest = RandomForest(random_state=RANDOM_STATE).fit(train_table, train_target)
    boosting = train_gb_pipeline(train_table, train_target)
    logistic = LogisticRegression(max_iter=1000).fit(train_table, train_target)

    # Stack the predictions and scores for each model.
    scores = np.column_stack([
        forest_scores(forest, evaluation_table),
        boosting.predict_proba(evaluation_table)[:, 1],
        logistic.predict_proba(evaluation_table)[:, 1],
    ])
    # Return the predictions and scores for each model.
    predictions = np.column_stack([
        forest.predict(evaluation_table),
        boosting.predict(evaluation_table),
        logistic.predict(evaluation_table),
    ])
    return scores, predictions


def run_stacking(train_features, test_features, train_target, test_target):
    """Train the meta-model on the out-of-fold scores from the base models and evaluate on the test set."""
    print("\nExperiment 2: Stacking and Baseline Models")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    out_of_fold_scores = np.empty((len(train_target), 3))
    # Each row gets scores from base models fitted on the other folds.
    for fit_rows, validation_rows in folds.split(train_features, train_target):
        fold_scores, _ = score_base_models(
            train_features.iloc[fit_rows],
            train_target[fit_rows],
            train_features.iloc[validation_rows],
        )
        out_of_fold_scores[validation_rows] = fold_scores

    meta_model = LogisticRegression(max_iter=1000)
    meta_model.fit(out_of_fold_scores, train_target)
    test_scores, test_predictions = score_base_models(
        train_features, train_target, test_features
    )
    base_model_names = [
        "Scratch Random Forest",
        "Gradient Boosting",
        "Logistic Regression",
    ]
    for model_column, base_model_name in enumerate(base_model_names):
        base_predictions = test_predictions[:, model_column]
        base_scores = test_scores[:, model_column]
        print_scores(base_model_name, test_target, base_predictions, base_scores)

    stacking_predictions = meta_model.predict(test_scores)
    stacking_scores = meta_model.predict_proba(test_scores)[:, 1]
    print_scores("Stacking", test_target, stacking_predictions, stacking_scores)

#----------------Experiment 3: Online Learning-------------------------------------------------------------
def run_online_learning(features, target, beta=0.05, random_state=RANDOM_STATE, verbose=True):
    """Compare experts fitted once on the base data with experts that are refitted
    on all data seen so far, with equal or adaptive weights on the experts' scores.
    Each batch is scored before its labels are used for any update."""
    base_features, stream_features, base_target, stream_target = train_test_split(
        features, target, train_size=0.4, stratify=target, random_state=random_state
    )
    expert_names = ["Random Forest", "Gradient Boosting", "Logistic Regression"]
    fixed_expert_scores, _ = score_base_models(base_features, base_target, stream_features)
    fixed_scores = fixed_expert_scores.mean(axis=1)
    retrained_scores = np.empty(len(stream_target))
    weighted_scores = np.empty(len(stream_target))
    weights = np.full(len(expert_names), 1 / len(expert_names))

    batches = np.array_split(np.arange(len(stream_target)), 5)
    for batch_number, rows in enumerate(batches, start=1):
        seen_features = pd.concat([base_features, stream_features.iloc[:rows[0]]])
        seen_target = np.concatenate([base_target, stream_target[:rows[0]]])
        batch_scores, batch_votes = score_base_models(
            seen_features, seen_target, stream_features.iloc[rows]
        )
        batch_target = stream_target[rows]
        retrained_scores[rows] = batch_scores.mean(axis=1)
        weighted_scores[rows] = batch_scores @ weights

        # Weighted-majority style update: shrink an expert's weight by (1 - beta) for every mistake.
        expert_mistakes = (batch_votes != batch_target[:, None]).sum(axis=0)
        weights *= (1 - beta) ** expert_mistakes
        weights /= weights.sum()
        if verbose:
            weight_summary = ", ".join(
                f"{name}={weight:.3f}" for name, weight in zip(expert_names, weights)
            )
            print(f"  Batch {batch_number}: trained on {len(seen_target)} rows, "
                  f"updated weights: {weight_summary}")

    results = {
        "Fixed experts, equal weights": fixed_scores,
        "Retrained experts, equal weights": retrained_scores,
        "Retrained experts, adaptive score weights": weighted_scores,
    }
    if verbose:
        for name, scores in results.items():
            print_scores(name, stream_target, scores > 0.5, scores)
    return {
        name: (f1_score(stream_target, scores > 0.5), roc_auc_score(stream_target, scores))
        for name, scores in results.items()
    }


def run_online_learning_repeats(features, target, repeats=10):
    """Repeat the online experiment over several random base/stream splits."""
    print("\nExperiment 3: Online learning")
    run_online_learning(features, target)
    print(f"\nMean over {repeats} random base/stream splits:")
    runs = [
        run_online_learning(features, target, random_state=seed, verbose=False)
        for seed in range(repeats)
    ]
    fixed_name = "Fixed experts, equal weights"
    for name in runs[0]:
        f1s = np.array([run[name][0] for run in runs])
        aucs = np.array([run[name][1] for run in runs])
        line = (f"{name}: F1={f1s.mean():.4f} (std {f1s.std():.4f}), "
                f"ROC AUC={aucs.mean():.4f} (std {aucs.std():.4f})")
        if name != fixed_name:
            wins = sum(run[name][1] > run[fixed_name][1] for run in runs)
            line += f", higher AUC than fixed in {wins}/{repeats} splits"
        print(line)


def main():
    """Load the dataset and run the 3 experiments above."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=root / "datasets" / "student-mat.csv"
    )
    args = parser.parse_args()
    features, target = load_features(args.dataset)
    print(f"Loaded {len(target)} students, including {target.sum()} at risk")
    train_features, test_features, train_target, test_target = train_test_split(
        features, target, test_size=0.25, stratify=target, random_state=RANDOM_STATE
    )
    run_stacking(train_features, test_features, train_target, test_target)
    run_feature_selection(train_features, test_features, train_target, test_target)
    run_online_learning_repeats(features, target)


if __name__ == "__main__":
    main()
