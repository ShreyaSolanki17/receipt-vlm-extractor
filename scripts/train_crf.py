"""Train a CRF tagger on CORD token-level data and report token-level metrics."""
import sklearn_crfsuite
from sklearn_crfsuite import metrics

from src.data.cord import get_label_names, load_cord_split
from src.features import sent2features


def build_dataset(split: str):
    ds = load_cord_split(split)
    labels = get_label_names(ds)
    X = [sent2features(ex["words"], ex["bboxes"]) for ex in ds]
    y = [[labels[t] for t in ex["ner_tags"]] for ex in ds]
    return X, y


def main():
    X_train, y_train = build_dataset("train")
    X_val, y_val = build_dataset("validation")

    crf = sklearn_crfsuite.CRF(
        algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=100,
        all_possible_transitions=True,
    )
    crf.fit(X_train, y_train)

    y_pred = crf.predict(X_val)
    label_names = sorted(l for l in crf.classes_ if l != "O")
    print(metrics.flat_classification_report(y_val, y_pred, labels=label_names, digits=3))


if __name__ == "__main__":
    main()
