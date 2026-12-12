import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split,
)
from sklearn.pipeline import Pipeline

from student_project.student_project import RandomForest, train_gb_pipeline

from .common import (
    best_threshold, build_preprocessor, compare_pairs, forest_scores, load_features,
    print_scores, summarize_runs,
)


RANDOM_STATE = 42
REPEATS = 10
ONLINE_REPEATS = 20
K_CANDIDATES_ROUND_1 = [5, 10, 20]
K_CANDIDATES_ROUND_2 = [5, 10, 20, 30, 40]

#----------------Experiment 1: Feature Selection-------------------------------------------------------------
def tuned_test_result(model, train_features, train_target, test_features, test_target, folds):
    """Fit the model, pick its F1 threshold from out-of-fold training scores,
    and return (F1, ROC AUC) on the test set."""
    out_of_fold_scores = cross_val_predict(
        model, train_features, train_target, cv=folds, method="predict_proba"
    )[:, 1]
    threshold = best_threshold(train_target, out_of_fold_scores)
    test_scores = model.fit(train_features, train_target).predict_proba(test_features)[:, 1]
    return f1_score(test_target, test_scores >= threshold), roc_auc_score(test_target, test_scores)


def raw_fields_used(raw_columns, encoded_names):
    """Return the raw input columns that at least one selected encoded column comes from.
    A one-hot column such as text__higher_yes still requires the raw field "higher"."""
    stripped = [name.split("__", 1)[1] for name in encoded_names]
    return [
        column for column in raw_columns
        if any(name == column or name.startswith(column + "_") for name in stripped)
    ]


def run_feature_selection(train_features, test_features, train_target, test_target,
                          k_candidates, verbose=True):
    """Compare Gradient Boosting on all encoded features with Gradient Boosting on
    a reduced set of k features, where k is chosen by training-set cross-validation
    ROC AUC. The F1 threshold is chosen separately, on out-of-fold training scores.
    Returns the scores, the chosen k and the number of raw fields still needed."""
    def make_model(k):
        return Pipeline([
            ("preprocessor", build_preprocessor(train_features)),
            ("selector", SelectKBest(score_func=f_classif, k=k)),
            ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
        ])

    # The 30 raw features one-hot encode to 56 columns, and every fold keeps all
    # categories, so any k up to 40 is valid. "all" is excluded so the reduced
    # model is always genuinely different from the baseline.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        make_model(k_candidates[0]), {"selector__k": k_candidates}, scoring="roc_auc", cv=folds
    )
    search.fit(train_features, train_target)
    best_k = search.best_params_["selector__k"]
    selected_model = search.best_estimator_
    encoded_names = selected_model.named_steps["preprocessor"].get_feature_names_out()
    selected_names = encoded_names[selected_model.named_steps["selector"].get_support()]
    raw_fields = raw_fields_used(train_features.columns, selected_names)
    if verbose:
        print(f"Selected k={best_k}: {len(selected_names)} of {len(encoded_names)} encoded columns, "
              f"covering {len(raw_fields)} of {train_features.shape[1]} raw fields")
        print(", ".join(selected_names))

    args = (train_features, train_target, test_features, test_target, folds)
    return {
        "Gradient Boosting, all features": tuned_test_result(make_model("all"), *args),
        "Gradient Boosting, reduced features": tuned_test_result(make_model(best_k), *args),
    }, best_k, len(raw_fields)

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
    """Train the meta-model on the out-of-fold scores from the base models and evaluate on the test set.
    Each base model's F1 threshold is chosen on its out-of-fold training scores. The stacking
    threshold is chosen on out-of-fold meta-model predictions, but the base-model features
    those meta-models were trained on came from the whole training set, so the stacking
    threshold is only approximately out-of-fold. The test ROC AUC does not depend on it."""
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
    # The fitted meta-model has seen every training row, so its threshold is chosen on
    # out-of-fold meta predictions from meta-models fitted on the other folds.
    meta_out_of_fold_scores = cross_val_predict(
        LogisticRegression(max_iter=1000), out_of_fold_scores, train_target,
        cv=folds, method="predict_proba",
    )[:, 1]
    test_scores, _ = score_base_models(train_features, train_target, test_features)

    # Each entry pairs a model's out-of-fold training scores with its test scores.
    model_scores = {
        "Scratch Random Forest": (out_of_fold_scores[:, 0], test_scores[:, 0]),
        "Gradient Boosting": (out_of_fold_scores[:, 1], test_scores[:, 1]),
        "Logistic Regression": (out_of_fold_scores[:, 2], test_scores[:, 2]),
        "Stacking": (meta_out_of_fold_scores, meta_model.predict_proba(test_scores)[:, 1]),
    }
    results = {}
    for name, (train_scores, scores) in model_scores.items():
        threshold = best_threshold(train_target, train_scores)
        results[name] = (
            f1_score(test_target, scores >= threshold),
            roc_auc_score(test_target, scores),
        )
    return results

#----------------Experiment 3: Online Learning-------------------------------------------------------------
def run_online_learning(features, target, beta=0.05, random_state=RANDOM_STATE, verbose=True):
    """Compare experts fitted once on the base data with experts that are refitted
    on all data seen so far, each with equal or adaptive weights on the experts' scores.
    Adaptive weights are the online (weighted-majority style) part; refitting is
    periodic batch retraining. Each batch is scored, and its threshold chosen, before
    its labels are used for any update."""
    base_features, stream_features, base_target, stream_target = train_test_split(
        features, target, train_size=0.4, stratify=target, random_state=random_state
    )
    expert_names = ["Random Forest", "Gradient Boosting", "Logistic Regression"]
    method_names = [
        "Fixed experts, equal weights",
        "Fixed experts, adaptive score weights",
        "Retrained experts, equal weights",
        "Retrained experts, adaptive score weights",
    ]

    # Every method starts from the same threshold history: out-of-fold equal-weight
    # scores on the base data. Later batches add each method's own stream scores.
    base_out_of_fold_scores = np.empty(len(base_target))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for fit_rows, validation_rows in folds.split(base_features, base_target):
        fold_scores, _ = score_base_models(
            base_features.iloc[fit_rows], base_target[fit_rows], base_features.iloc[validation_rows]
        )
        base_out_of_fold_scores[validation_rows] = fold_scores.mean(axis=1)
    score_history = {name: [base_out_of_fold_scores] for name in method_names}
    target_history = [base_target]
    predictions = {name: np.empty(len(stream_target), dtype=int) for name in method_names}

    fixed_expert_scores, fixed_expert_votes = score_base_models(
        base_features, base_target, stream_features
    )
    fixed_scores = fixed_expert_scores.mean(axis=1)
    fixed_weighted_scores = np.empty(len(stream_target))
    retrained_scores = np.empty(len(stream_target))
    retrained_weighted_scores = np.empty(len(stream_target))
    fixed_weights = np.full(len(expert_names), 1 / len(expert_names))
    retrained_weights = fixed_weights.copy()

    def update(weights, votes, batch_target):
        # Weighted-majority style update: shrink an expert's weight by (1 - beta) for every mistake.
        expert_mistakes = (votes != batch_target[:, None]).sum(axis=0)
        weights *= (1 - beta) ** expert_mistakes
        weights /= weights.sum()

    batches = np.array_split(np.arange(len(stream_target)), 5)
    for batch_number, rows in enumerate(batches, start=1):
        seen_features = pd.concat([base_features, stream_features.iloc[:rows[0]]])
        seen_target = np.concatenate([base_target, stream_target[:rows[0]]])
        batch_scores, batch_votes = score_base_models(
            seen_features, seen_target, stream_features.iloc[rows]
        )
        batch_target = stream_target[rows]
        fixed_weighted_scores[rows] = fixed_expert_scores[rows] @ fixed_weights
        retrained_scores[rows] = batch_scores.mean(axis=1)
        retrained_weighted_scores[rows] = batch_scores @ retrained_weights

        batch_method_scores = {
            "Fixed experts, equal weights": fixed_scores[rows],
            "Fixed experts, adaptive score weights": fixed_weighted_scores[rows],
            "Retrained experts, equal weights": retrained_scores[rows],
            "Retrained experts, adaptive score weights": retrained_weighted_scores[rows],
        }
        history_target = np.concatenate(target_history)
        for name, scores in batch_method_scores.items():
            threshold = best_threshold(history_target, np.concatenate(score_history[name]))
            predictions[name][rows] = scores >= threshold
            score_history[name].append(scores)
        target_history.append(batch_target)

        update(fixed_weights, fixed_expert_votes[rows], batch_target)
        update(retrained_weights, batch_votes, batch_target)
        if verbose:
            for label, weights in [("fixed", fixed_weights), ("retrained", retrained_weights)]:
                weight_summary = ", ".join(
                    f"{name}={weight:.3f}" for name, weight in zip(expert_names, weights)
                )
                print(f"  Batch {batch_number} {label} experts (trained on "
                      f"{len(base_target) if label == 'fixed' else len(seen_target)} rows), "
                      f"updated weights: {weight_summary}")

    results = {
        "Fixed experts, equal weights": fixed_scores,
        "Fixed experts, adaptive score weights": fixed_weighted_scores,
        "Retrained experts, equal weights": retrained_scores,
        "Retrained experts, adaptive score weights": retrained_weighted_scores,
    }
    if verbose:
        for name, scores in results.items():
            print_scores(name, stream_target, predictions[name], scores)
    return {
        name: (f1_score(stream_target, predictions[name]), roc_auc_score(stream_target, scores))
        for name, scores in results.items()
    }


def run_online_learning_repeats(features, target, repeats=ONLINE_REPEATS):
    """Repeat the online experiment over several random base/stream splits."""
    print("\nExperiment 3: Online learning")
    print("Adaptive weights = online weighted-majority style update using only the current batch's errors.")
    print("Retrained experts = periodic batch retraining on all data seen so far.")
    print("F1 uses a threshold re-chosen before each batch from all labelled scores seen so far,")
    print("so F1 differences mix weighting with threshold calibration; ROC AUC isolates the weighting.")
    run_online_learning(features, target)
    print(f"\nMean over {repeats} random base/stream splits:")
    runs = [
        run_online_learning(features, target, random_state=seed, verbose=False)
        for seed in range(repeats)
    ]
    mean_table = summarize_runs(runs)
    print("Paired differences (effect of adaptive weights, then effect of retraining):")
    pair_table = compare_pairs(runs, [
        ("Fixed experts, adaptive score weights", "Fixed experts, equal weights"),
        ("Retrained experts, adaptive score weights", "Retrained experts, equal weights"),
        ("Retrained experts, equal weights", "Fixed experts, equal weights"),
    ])
    return runs, mean_table + [""] + pair_table


def split_data(features, target, seed):
    return train_test_split(features, target, test_size=0.25, stratify=target, random_state=seed)


def save_runs(path, runs, extra_columns=None):
    """Write one row per (split, model) with its F1 and ROC AUC to a CSV file."""
    rows = []
    for split, run in enumerate(runs):
        for model, (f1, roc_auc) in run.items():
            row = {"split": split, "model": model, "f1": f1, "roc_auc": roc_auc}
            if extra_columns is not None:
                row.update(extra_columns[split])
            rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved {path}")


def main():
    """Load the dataset and run the 3 experiments above."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=root / "datasets" / "student-mat.csv"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    args = parser.parse_args()
    features, target = load_features(args.dataset)
    print(f"Loaded {len(target)} students, including {target.sum()} at risk")
    print(f"Experiments 1 and 2 report the mean over {REPEATS} stratified 75/25 train/test splits.")
    print("F1 uses each model's threshold chosen on out-of-fold training scores "
          "(only approximately out-of-fold for Stacking).")

    summary = ["# Phase 2 results", "",
               "dF1 / dAUC = model minus baseline on the same split; "
               "wins = splits where the model is higher.", ""]

    print("\nExperiment 1: Feature selection")
    all_name, reduced_name = "Gradient Boosting, all features", "Gradient Boosting, reduced features"
    # Round 1 tested only strong reduction; round 2 added moderate k after seeing
    # round 1, on the same splits. Both rounds are reported.
    for round_number, k_candidates in enumerate([K_CANDIDATES_ROUND_1, K_CANDIDATES_ROUND_2], start=1):
        print(f"\nRound {round_number}: k chosen from {k_candidates}")
        run_feature_selection(*split_data(features, target, RANDOM_STATE), k_candidates)
        selection_runs, selection_details = [], []
        for seed in range(REPEATS):
            results, best_k, raw_count = run_feature_selection(
                *split_data(features, target, seed), k_candidates, verbose=False
            )
            selection_runs.append(results)
            selection_details.append({"k": best_k, "raw_fields_used": raw_count})
            print(f"  Split {seed}: k={best_k}, raw fields used {raw_count}/{features.shape[1]}, "
                  f"dF1={results[reduced_name][0] - results[all_name][0]:+.4f}, "
                  f"dAUC={results[reduced_name][1] - results[all_name][1]:+.4f}")
        mean_table = summarize_runs(selection_runs)
        pair_table = compare_pairs(selection_runs, [(reduced_name, all_name)])
        save_runs(args.results_dir / f"feature_selection_round{round_number}.csv",
                  selection_runs, selection_details)
        summary += [f"## Experiment 1: Feature selection, round {round_number} "
                    f"(k chosen from {k_candidates}, {REPEATS} splits)", ""]
        summary += mean_table + [""] + pair_table + [""]

    print("\nExperiment 2: Stacking and Baseline Models")
    stacking_runs = [
        run_stacking(*split_data(features, target, seed)) for seed in range(REPEATS)
    ]
    mean_table = summarize_runs(stacking_runs)
    pair_table = compare_pairs(stacking_runs, [
        ("Stacking", "Scratch Random Forest"),
        ("Stacking", "Gradient Boosting"),
        ("Stacking", "Logistic Regression"),
    ])
    save_runs(args.results_dir / "stacking.csv", stacking_runs)
    summary += [f"## Experiment 2: Stacking ({REPEATS} splits)", ""]
    summary += mean_table + [""] + pair_table + [""]

    online_runs, online_tables = run_online_learning_repeats(features, target)
    save_runs(args.results_dir / "online_learning.csv", online_runs)
    summary += [f"## Experiment 3: Online learning ({ONLINE_REPEATS} splits)", ""]
    summary += online_tables + [""]

    summary_path = args.results_dir / "summary.md"
    summary_path.write_text("\n".join(summary))
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
