"""
Week 04 Practical Assignment: Evaluation and Decision Tree
Dataset: scikit-learn Wine dataset (built-in; no external download required).
Run: python decision_tree_evaluation.py
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

RANDOM_STATE = 42
OUT = Path(__file__).resolve().parent / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    wine = load_wine()
    X, y = wine.data, wine.target
    labels = list(wine.target_names)

    # Hold out the test set before any model selection. It is not used for tuning.
    X_devpool, X_test, y_devpool, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []

    # Required comparison: depths 1, 3 and 5, evaluated on stratified folds.
    print("\n=== Required depth comparison (5-fold CV on development pool) ===")
    for depth in [1, 3, 5]:
        model = Pipeline([
            ("tree", DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE))
        ])
        scores = cross_validate(
            model, X_devpool, y_devpool, cv=cv,
            scoring={"accuracy": "accuracy", "macro_f1": "f1_macro"},
            return_train_score=True
        )
        row = {
            "max_depth": depth,
            "mean_train_accuracy": scores["train_accuracy"].mean(),
            "mean_cv_accuracy": scores["test_accuracy"].mean(),
            "mean_cv_macro_f1": scores["test_macro_f1"].mean()
        }
        rows.append(row)
        print(
            f"depth={depth}: train accuracy={row['mean_train_accuracy']:.3f}, "
            f"CV accuracy={row['mean_cv_accuracy']:.3f}, "
            f"CV macro-F1={row['mean_cv_macro_f1']:.3f}"
        )

    pd.DataFrame(rows).to_csv(OUT / "depth_comparison.csv", index=False)

    # Small depth/leaf-size grid; all selection uses development folds only.
    pipe = Pipeline([
        ("tree", DecisionTreeClassifier(random_state=RANDOM_STATE))
    ])
    param_grid = {
        "tree__max_depth": [1, 2, 3, 4, 5, None],
        "tree__min_samples_leaf": [1, 2, 4, 6]
    }
    search = GridSearchCV(
        pipe, param_grid=param_grid, scoring="f1_macro",
        cv=cv, n_jobs=-1, return_train_score=True, refit=True
    )
    search.fit(X_devpool, y_devpool)

    results = pd.DataFrame(search.cv_results_)[[
        "param_tree__max_depth", "param_tree__min_samples_leaf",
        "mean_train_score", "mean_test_score", "std_test_score", "rank_test_score"
    ]].sort_values(["rank_test_score", "param_tree__max_depth"], na_position="last")
    results.to_csv(OUT / "grid_search_results.csv", index=False)

    best = search.best_estimator_
    # Final test evaluation occurs once, after model selection is complete.
    pred = best.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    report_dict = classification_report(
        y_test, pred, labels=[0, 1, 2], target_names=labels,
        output_dict=True, zero_division=0
    )
    report_text = classification_report(
        y_test, pred, labels=[0, 1, 2], target_names=labels, zero_division=0
    )
    pd.DataFrame(cm, index=[f"actual_{x}" for x in labels],
                 columns=[f"predicted_{x}" for x in labels]).to_csv(OUT / "test_confusion_matrix.csv")
    pd.DataFrame(report_dict).transpose().to_csv(OUT / "per_class_scores.csv")

    # Find the largest off-diagonal cell to explain a real observed class error.
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    if off_diag.max() > 0:
        actual_i, pred_i = np.unravel_index(np.argmax(off_diag), off_diag.shape)
        error_note = (
            f"The largest observed class error was actual '{labels[actual_i]}' "
            f"predicted as '{labels[pred_i]}' ({int(off_diag[actual_i, pred_i])} case(s)). "
            "A decision tree makes threshold-based splits; overlapping feature patterns "
            "can send a sample down a branch associated with another class."
        )
    else:
        error_note = (
            "No off-diagonal errors occurred on this test split. This does not prove "
            "the model is error-free on new data; the test set is small."
        )

    # Independent regression-metrics demonstration on a small numeric example.
    y_true_reg = np.array([3.0, -0.5, 2.0, 7.0])
    y_pred_reg = np.array([2.5, 0.0, 2.0, 8.0])
    regression = {
        "actual": y_true_reg.tolist(),
        "predicted": y_pred_reg.tolist(),
        "MAE": float(mean_absolute_error(y_true_reg, y_pred_reg)),
        "MSE": float(mean_squared_error(y_true_reg, y_pred_reg)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_reg, y_pred_reg))),
        "R2": float(r2_score(y_true_reg, y_pred_reg))
    }

    summary = {
        "dataset": "scikit-learn Wine dataset",
        "dataset_shape": {"samples": int(X.shape[0]), "features": int(X.shape[1]), "classes": labels},
        "split": {
            "method": "stratified hold-out; 80% development pool / 20% final test",
            "development_pool_samples": int(len(y_devpool)),
            "test_samples": int(len(y_test)),
            "random_state": RANDOM_STATE
        },
        "selection": {
            "method": "5-fold StratifiedKFold GridSearchCV on development pool",
            "scoring": "macro F1",
            "best_parameters": search.best_params_,
            "best_mean_cv_macro_f1": float(search.best_score_)
        },
        "test_metrics": {
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_f1": float(f1_score(y_test, pred, average="macro")),
            "confusion_matrix": cm.tolist(),
            "class_names": labels
        },
        "largest_class_error_observation": error_note,
        "regression_example": regression,
        "software": {"python": sys.version.split()[0], "scikit_learn": sklearn.__version__, "pandas": pd.__version__}
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "classification_report.txt").write_text(report_text)
    (OUT / "run_log.txt").write_text(
        "=== Required depth comparison ===\n" +
        pd.DataFrame(rows).to_string(index=False) +
        "\n\n=== Selected configuration ===\n" +
        f"{search.best_params_}\nBest mean CV macro-F1: {search.best_score_:.4f}\n" +
        f"Test accuracy: {accuracy_score(y_test, pred):.4f}\n" +
        f"Test macro-F1: {f1_score(y_test, pred, average='macro'):.4f}\n\n" +
        "=== Labeled test confusion matrix (rows=actual, columns=predicted) ===\n" +
        pd.DataFrame(cm, index=labels, columns=labels).to_string() +
        "\n\n=== Per-class report ===\n" + report_text +
        "\n=== Class-error observation ===\n" + error_note +
        "\n\n=== Regression metrics example ===\n" + json.dumps(regression, indent=2)
    )

    print("\n=== Selected configuration ===")
    print(search.best_params_)
    print(f"Best mean CV macro-F1: {search.best_score_:.3f}")
    print(f"Final test accuracy: {accuracy_score(y_test, pred):.3f}")
    print(f"Final test macro-F1: {f1_score(y_test, pred, average='macro'):.3f}")
    print("\nConfusion matrix (rows=actual, columns=predicted):")
    print(pd.DataFrame(cm, index=labels, columns=labels))
    print("\nPer-class report:")
    print(report_text)
    print("\nObservation:", error_note)
    print("\nRegression example:", json.dumps(regression, indent=2))
    print(f"\nOutputs saved in: {OUT}")

if __name__ == "__main__":
    main()
