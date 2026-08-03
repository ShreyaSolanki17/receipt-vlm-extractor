"""Train a CRF tagger on CORD token-level data, report token-level metrics,
and persist the trained model for the API (src/api.py) to load."""
from pathlib import Path

import joblib
import sklearn_crfsuite
from sklearn_crfsuite import metrics

from src.data.cord import get_label_names, load_cord_split
from src.features import sent2features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "crf_model.joblib"


# use_totals_kw off by default - measured net negative, see src/features.py.
def build_dataset(split: str, use_bbox: bool = True, use_totals_kw: bool = False):
    ds = load_cord_split(split)
    labels = get_label_names(ds)
    X = [sent2features(ex["words"], ex["bboxes"], use_bbox, use_totals_kw) for ex in ds]
    y = [[labels[t] for t in ex["ner_tags"]] for ex in ds]
    return X, y


def train_crf(X_train, y_train, c1: float = 0.1, c2: float = 0.1):
    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs", c1=c1, c2=c2, max_iterations=100,
        all_possible_transitions=True,
    )
    crf.fit(X_train, y_train)
    return crf


def main():
    X_train, y_train = build_dataset("train")
    X_val, y_val = build_dataset("validation")

    crf = train_crf(X_train, y_train)

    y_pred = crf.predict(X_val)
    label_names = sorted(l for l in crf.classes_ if l != "O")
    print(metrics.flat_classification_report(y_val, y_pred, labels=label_names, digits=3))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(crf, MODEL_PATH)
    print(f"\nWrote {MODEL_PATH}")


if __name__ == "__main__":
    main()
