"""CRF ablation: regularization sweep (c1/c2) and bbox-feature ablation.

Both measured with token-level weighted F1 on the validation split (same
metric train_crf.py reports), since this is about which model/feature
choices to make, not the field-level portfolio number from run_field_eval.py.
"""
from sklearn_crfsuite import metrics

from scripts.train_crf import build_dataset, train_crf


def weighted_f1(crf, X_val, y_val) -> float:
    y_pred = crf.predict(X_val)
    label_names = sorted(l for l in crf.classes_ if l != "O")
    return metrics.flat_f1_score(y_val, y_pred, labels=label_names, average="weighted")


def regularization_sweep():
    X_train, y_train = build_dataset("train")
    X_val, y_val = build_dataset("validation")

    print("=== regularization sweep (c1, c2) ===")
    for c1, c2 in [(0.01, 0.01), (0.1, 0.1), (0.5, 0.5), (1.0, 1.0)]:
        crf = train_crf(X_train, y_train, c1=c1, c2=c2)
        f1 = weighted_f1(crf, X_val, y_val)
        print(f"c1={c1:<5} c2={c2:<5} weighted_f1={f1:.3f}")


def bbox_ablation():
    print("=== bbox feature ablation ===")
    for use_bbox in [True, False]:
        X_train, y_train = build_dataset("train", use_bbox=use_bbox)
        X_val, y_val = build_dataset("validation", use_bbox=use_bbox)
        crf = train_crf(X_train, y_train)
        f1 = weighted_f1(crf, X_val, y_val)
        print(f"use_bbox={use_bbox:<5} weighted_f1={f1:.3f}")


if __name__ == "__main__":
    regularization_sweep()
    bbox_ablation()
