"""
classifier.py - Random Forest Classification for Cyber Attack Detection

This module trains a Random Forest classifier for each attack type (DoS, Probe,
U2R, R2L) and produces confusion matrices and accuracy scores, as described
in Section V of the report.

Reference:
    R.-F. Hong, S.-C. Horng and S.-S. Lin, "Machine Learning in Cyber Security
    Analytics using NSL-KDD Dataset," 2021.
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)


ATTACK_TYPES = ["DoS", "Probe", "U2R", "R2L"]


def train_random_forest(X_train, y_train,
                        n_estimators: int = 100,
                        random_state: int = 42):
    """
    Train a Random Forest classifier.

    Parameters
    ----------
    X_train      : feature matrix
    y_train      : binary labels (0 = Normal, 1 = Attack)
    n_estimators : number of trees in the forest
    random_state : seed for reproducibility

    Returns
    -------
    model : fitted RandomForestClassifier
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test, attack_type: str):
    """
    Evaluate the trained model and return a results dictionary containing
    the confusion matrix, accuracy, precision, recall, and F1 score.

    The confusion matrix layout matches the report:
        [TN  FP]      [00] = predicted no attack & correct
        [FN  TP]      [11] = predicted attack & correct
                      [01] = predicted no attack but was attack (miss)
                      [10] = predicted attack but was normal (false alarm)

    Parameters
    ----------
    model       : fitted classifier
    X_test      : test features
    y_test      : true binary labels
    attack_type : name for display ('DoS', 'Probe', etc.)

    Returns
    -------
    results : dict
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    results = {
        "attack_type": attack_type,
        "confusion_matrix": cm.tolist(),
        "accuracy": round(acc, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "f1_score": round(f1, 6),
        "classification_report": classification_report(
            y_test, y_pred, target_names=["Normal", attack_type], output_dict=True
        ),
    }
    return results


def print_results(results: dict) -> None:
    """Pretty-print evaluation results for one attack type."""
    attack = results["attack_type"]
    cm = np.array(results["confusion_matrix"])
    acc = results["accuracy"]

    print(f"\n{'='*55}")
    print(f"  {attack} Attack Detection — Random Forest Results")
    print(f"{'='*55}")
    print(f"\n  Confusion Matrix:")
    print(f"                  Predicted Normal   Predicted {attack}")
    print(f"  Actual Normal   {cm[0][0]:>10}         {cm[0][1]:>10}")
    print(f"  Actual {attack:<8} {cm[1][0]:>10}         {cm[1][1]:>10}")
    print(f"\n  Accuracy  : {acc * 100:.2f}%")
    print(f"  Precision : {results['precision'] * 100:.2f}%")
    print(f"  Recall    : {results['recall'] * 100:.2f}%")
    print(f"  F1 Score  : {results['f1_score'] * 100:.2f}%")
    print(f"{'='*55}\n")


def save_results(all_results: list, output_dir: str = "results") -> None:
    """Save all evaluation results to a JSON file."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, "evaluation_results.json")
    with open(filepath, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[✓] Results saved to {filepath}")


def save_model(model, attack_type: str, output_dir: str = "results/models") -> None:
    """Persist a trained model to disk using joblib."""
    import joblib
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, f"rf_{attack_type.lower()}.joblib")
    joblib.dump(model, filepath)
    print(f"[✓] Model saved to {filepath}")
