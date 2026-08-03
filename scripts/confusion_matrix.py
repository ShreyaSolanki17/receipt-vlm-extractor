"""Per-tag confusion matrix for the CRF, on the real CORD test split.

Stage (a) of the row/column feature work: confirm which tag pairs are
actually being confused before spending time on row/column features.
"""
import json
from itertools import chain
from pathlib import Path

import joblib
from sklearn.metrics import confusion_matrix

from scripts.train_crf import MODEL_PATH, build_dataset

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "confusion_matrix.json"


def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f"No trained model at {MODEL_PATH}. Run `python -m scripts.train_crf` first.")
    crf = joblib.load(MODEL_PATH)

    X_test, y_test = build_dataset("test")
    y_pred = crf.predict(X_test)

    y_true_flat = list(chain.from_iterable(y_test))
    y_pred_flat = list(chain.from_iterable(y_pred))

    labels = sorted(set(y_true_flat) | set(y_pred_flat))
    cm = confusion_matrix(y_true_flat, y_pred_flat, labels=labels)

    confusions = []
    for i, true_label in enumerate(labels):
        for j, pred_label in enumerate(labels):
            if i != j and cm[i][j] > 0:
                confusions.append({"true": true_label, "pred": pred_label, "count": int(cm[i][j])})
    confusions.sort(key=lambda c: -c["count"])

    print(f"{len(y_true_flat)} tokens, {len(labels)} labels\n")
    print("Top confused pairs (true -> predicted):")
    for c in confusions[:25]:
        print(f"  {c['true']:<30} -> {c['pred']:<30} {c['count']}")

    results = {
        "labels": labels,
        "confusion_matrix": cm.tolist(),
        "top_confusions": confusions[:30],
    }
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
