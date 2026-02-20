"""
main.py - Full Pipeline: Enhancing Cyber Security with Machine Learning

This script reproduces the complete workflow described in the project report:

    1. Download / Load the NSL-KDD dataset
    2. Explore & visualize attack distribution
    3. Encode categorical features
    4. For each attack type (DoS, Probe, U2R, R2L):
        a. Prepare binary classification data
        b. Train a Random Forest classifier
        c. Evaluate with confusion matrix & accuracy
        d. Save model
    5. Generate comparison charts & PMF analysis

Authors: D. Taysı & A. B. Koçer — Istanbul Technical University
"""

import sys
import os
import warnings

# Ensure the project root is on the path so `src` can be imported
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data_loader import (
    load_nsl_kdd,
    encode_features,
    prepare_binary_data,
    get_attack_distribution,
    COLUMN_NAMES,
)
from src.classifier import (
    ATTACK_TYPES,
    train_random_forest,
    evaluate_model,
    print_results,
    save_results,
    save_model,
)
from src.visualizer import (
    plot_attack_distribution,
    plot_all_confusion_matrices,
    plot_accuracy_comparison,
    plot_pmf,
    plot_feature_importance,
)

warnings.filterwarnings("ignore")


def main():
    print("=" * 60)
    print("  Enhancing Cyber Security with Machine Learning")
    print("  Istanbul Technical University")
    print("=" * 60)

    # ── Step 1: Load Dataset ─────────────────────────────────────
    print("\n[1/5] Loading NSL-KDD Dataset ...")
    train_df, test_df = load_nsl_kdd(data_dir=os.path.join(PROJECT_ROOT, "data"))
    print(f"      Training samples : {len(train_df):,}")
    print(f"      Testing samples  : {len(test_df):,}")

    # ── Step 2: Explore & Visualize ──────────────────────────────
    print("\n[2/5] Exploring Attack Distribution ...")
    train_dist = get_attack_distribution(train_df)
    test_dist = get_attack_distribution(test_df)

    print("\n  Training Set:")
    print(train_dist.to_string(index=False))
    print("\n  Testing Set:")
    print(test_dist.to_string(index=False))

    plot_attack_distribution(train_dist,
                             title="Attack Distribution — Training Set",
                             filename="attack_distribution_train.png")
    plot_attack_distribution(test_dist,
                             title="Attack Distribution — Test Set",
                             filename="attack_distribution_test.png")

    # ── Step 3: Encode Features ──────────────────────────────────
    print("\n[3/5] Encoding Categorical Features ...")
    train_df, test_df, encoders = encode_features(train_df, test_df)
    feature_cols = [c for c in train_df.columns if c not in ("label", "attack_type")]
    print(f"      Features used: {len(feature_cols)}")

    # ── Step 4: Train & Evaluate per Attack Type ─────────────────
    print("\n[4/5] Training Random Forest for Each Attack Type ...")
    all_results = []

    for attack in ATTACK_TYPES:
        print(f"\n  ── {attack} ──")
        X_train, X_test, y_train, y_test = prepare_binary_data(
            train_df, test_df, attack
        )
        print(f"     Train: {len(X_train):,} samples  |  Test: {len(X_test):,} samples")

        # Train
        model = train_random_forest(X_train, y_train)

        # Evaluate
        results = evaluate_model(model, X_test, y_test, attack)
        print_results(results)
        all_results.append(results)

        # Save model
        save_model(model, attack,
                   output_dir=os.path.join(PROJECT_ROOT, "results", "models"))

        # Feature importance plot
        plot_feature_importance(model, feature_cols, attack)

    # Save combined results
    save_results(all_results, output_dir=os.path.join(PROJECT_ROOT, "results"))

    # ── Step 5: Comparison & PMF ─────────────────────────────────
    print("\n[5/5] Generating Comparison Visualizations ...")
    plot_all_confusion_matrices(all_results)
    plot_accuracy_comparison(all_results)
    plot_pmf(all_results)

    # ── Summary ──────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    for r in all_results:
        print(f"  {r['attack_type']:<8}  Accuracy: {r['accuracy']*100:.2f}%"
              f"   Precision: {r['precision']*100:.2f}%"
              f"   Recall: {r['recall']*100:.2f}%"
              f"   F1: {r['f1_score']*100:.2f}%")
    print("=" * 60)
    print("\n[✓] All done! Check the 'results/' folder for outputs.\n")


if __name__ == "__main__":
    main()
