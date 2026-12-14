"""MSCS-633: German Credit fairness experiment using IBM AIF360 0.6.1.

Install: python -m pip install aif360==0.6.1 pandas numpy scikit-learn matplotlib
Run:     python aif360_german_credit_reproduce.py
Optional: --data path/to/german_credit.csv --output results

The official UCI CSV is downloaded if --data is omitted.
Good credit (UCI class 1) is favorable; bad credit (class 2) is unfavorable.
Age under 25 is the comparison group. This is an educational benchmark,
not a legally validated lending model.
"""
import argparse
import hashlib
import json
import logging
import platform
from pathlib import Path

# Optional AIF360 algorithms require extras; only Reweighing is used here.
logging.getLogger().setLevel(logging.ERROR)
import aif360
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from aif360.algorithms.preprocessing import Reweighing
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

URL = "https://archive.ics.uci.edu/static/public/144/data.csv"
SEED = 42
UNPRIV = [{"age_group": 0.0}]
PRIV = [{"age_group": 1.0}]
NUMERIC = ["Attribute2", "Attribute5", "Attribute8", "Attribute11",
           "Attribute16", "Attribute18"]
# Exclude age, personal status/sex and foreign-worker status from predictors;
# age is retained only for fairness measurement and training-weight assignment.
EXCLUDED = {"Attribute9", "Attribute13", "Attribute20"}
FEATURES = [f"Attribute{i}" for i in range(1, 21) if f"Attribute{i}" not in EXCLUDED]
CATEGORICAL = [c for c in FEATURES if c not in NUMERIC]

def as_aif(frame):
    return BinaryLabelDataset(
        df=frame[["credit_risk", "age_group"]].astype(float),
        label_names=["credit_risk"], protected_attribute_names=["age_group"],
        favorable_label=1.0, unfavorable_label=0.0,
    )

def dataset_metrics(d):
    m = BinaryLabelDatasetMetric(d, unprivileged_groups=UNPRIV, privileged_groups=PRIV)
    return {"under25_rate": m.base_rate(privileged=False),
            "age25plus_rate": m.base_rate(privileged=True),
            "SPD": m.statistical_parity_difference(), "DI": m.disparate_impact()}

def prediction_metrics(truth, predicted):
    prediction = truth.copy(deepcopy=True)
    prediction.labels = predicted.astype(float).reshape(-1, 1)
    m = ClassificationMetric(truth, prediction, unprivileged_groups=UNPRIV,
                             privileged_groups=PRIV)
    return {"accuracy": m.accuracy(),
            "balanced_accuracy": (m.true_positive_rate() + m.true_negative_rate()) / 2,
            "under25_rate": m.selection_rate(privileged=False),
            "age25plus_rate": m.selection_rate(privileged=True),
            "SPD": m.statistical_parity_difference(), "DI": m.disparate_impact(),
            "EOD": m.equal_opportunity_difference(), "AOD": m.average_odds_difference(),
            "under25_TPR": m.true_positive_rate(privileged=False),
            "age25plus_TPR": m.true_positive_rate(privileged=True),
            "under25_FPR": m.false_positive_rate(privileged=False),
            "age25plus_FPR": m.false_positive_rate(privileged=True)}

def counts(frame):
    return {str(g): {str(y): int(((frame.age_group == g) & (frame.credit_risk == y)).sum())
                     for y in [0, 1]} for g in [0, 1]}

def print_table(title, left, right):
    print("\n" + title)
    print(f"{'Metric':<26} {'Original':>12} {'Reweighted':>12}")
    print("-" * 52)
    for k in left:
        print(f"{k:<26} {left[k]:12.4f} {right[k]:12.4f}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Local copy of official UCI CSV")
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.data if args.data else URL)
    if len(raw) != 1000 or raw.isna().any().any() or set(raw["class"]) != {1, 2}:
        raise ValueError("Expected clean official UCI German Credit CSV: 1,000 rows, labels 1/2")
    raw["credit_risk"] = (raw["class"] == 1).astype(int)
    raw["age_group"] = (raw["Attribute13"] >= 25).astype(int)
    assert counts(raw) == {"0": {"0": 61, "1": 88}, "1": {"0": 239, "1": 612}}
    # Stratify jointly by group and label so both groups and classes are represented.
    strata = raw["age_group"].astype(str) + "_" + raw["credit_risk"].astype(str)
    train, test = train_test_split(raw, test_size=0.2, random_state=SEED, stratify=strata)
    assert set(train.index).isdisjoint(test.index)
    full, tr, te = map(as_aif, (raw, train, test))
    mitigation = Reweighing(unprivileged_groups=UNPRIV, privileged_groups=PRIV)
    rw = mitigation.fit_transform(tr)
    # AIF360 fits only against the training labels; test weights stay at one.
    assert np.allclose(te.instance_weights, 1)
    assert np.isclose(rw.instance_weights.sum(), len(train))
    assert np.isclose(dataset_metrics(rw)["SPD"], 0)
    pre = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    X_train = pre.fit_transform(train[FEATURES])
    X_test = pre.transform(test[FEATURES])
    models = {}
    for name, weights in (("original", tr.instance_weights),
                          ("reweighted", rw.instance_weights)):
        model = LogisticRegression(max_iter=2000, random_state=SEED, solver="lbfgs")
        model.fit(X_train, train.credit_risk, sample_weight=weights)
        predictions = model.predict(X_test)  # fixed 0.5 threshold
        models[name] = prediction_metrics(te, predictions)
    versions = {"python": platform.python_version(), "aif360": aif360.__version__,
                "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
                "numpy": np.__version__, "matplotlib": matplotlib.__version__}
    result = {
        "versions": versions, "source": URL, "seed": SEED,
        "csv_sha256": hashlib.sha256(raw.iloc[:, :21].to_csv(index=False).encode()).hexdigest(),
        "counts": {"full": counts(raw), "train": counts(train), "test": counts(test)},
        "full_labels": dataset_metrics(full), "train_original": dataset_metrics(tr),
        "train_reweighted": dataset_metrics(rw), "predictions": models,
        "weights": {"under25_good": mitigation.w_up_fav,
                    "under25_bad": mitigation.w_up_unfav,
                    "age25plus_good": mitigation.w_p_fav,
                    "age25plus_bad": mitigation.w_p_unfav},
    }
    print("GERMAN CREDIT | IBM AIF360 REWEIGHING + LOGISTIC REGRESSION")
    print("Versions:", json.dumps(versions))
    print(f"Source: {URL}")
    print(f"Rows: {len(raw)} | Train: {len(train)} | Test: {len(test)} | Seed: {SEED}")
    print("Groups: under 25 (0), age 25+ (1); favorable label: good credit")
    print("Counts (group: {bad, good}):", result["counts"])
    print("Full-dataset original labels:", {k: round(float(v), 6) for k, v in result["full_labels"].items()})
    print("AIF360 Reweighing fitted on training data only.")
    print("Training weights:", {k: round(float(v), 6) for k, v in result["weights"].items()})
    print_table("TRAINING LABEL DISTRIBUTION (weighted after mitigation)",
                result["train_original"], result["train_reweighted"])
    print_table("HELD-OUT TEST PREDICTIONS (same 200 unweighted cases)",
                models["original"], models["reweighted"])
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    pd.DataFrame(models).to_csv(out / "prediction_metrics.csv", index_label="metric")
    plot_results(result, out)
    print("\nSUCCESS: AIF360, original model and mitigated model completed.")
    print(f"Saved metrics.json, prediction_metrics.csv and comparison.png in {out}")

def plot_results(r, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, title, before, after in [
        (axes[0], "Training labels (n=800)", r["train_original"], r["train_reweighted"]),
        (axes[1], "Held-out predictions (n=200)", r["predictions"]["original"],
         r["predictions"]["reweighted"]),
    ]:
        x = np.arange(2)
        for j, (label, metrics, color) in enumerate(
            [("Original", before, "#355C7D"), ("Reweighted", after, "#248277")]
        ):
            rates = [100 * metrics[k] for k in ("under25_rate", "age25plus_rate")]
            bars = ax.bar(x + (j-.5)*.34, rates, .34, label=label, color=color)
            ax.bar_label(bars, labels=[f"{v:.1f}%" for v in rates], padding=3, fontsize=10)
        ax.set_xticks(x, ["Under 25", "Age 25+"])
        ax.set_ylim(0, 110)
        ax.set_ylabel("Favorable rate (%)")
        ax.set_title(title, fontsize=12, weight="bold")
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("German Credit: observed labels vs. predicted outcomes", fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    main()
