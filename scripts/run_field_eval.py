"""Field-level comparison: spaCy zero-shot baseline vs. trained CRF."""
import json

from src.baseline import extract as baseline_extract
from src.data.cord import get_label_names, load_cord_split, tags_to_schema
from src.eval import aggregate, score_example
from scripts.train_crf import build_dataset, train_crf


def main():
    X_train, y_train = build_dataset("train")
    X_val, y_val = build_dataset("validation")
    crf = train_crf(X_train, y_train)
    crf_preds = crf.predict(X_val)

    val_ds = load_cord_split("validation")
    labels = get_label_names(val_ds)

    baseline_scores, crf_scores = [], []
    for ex, gt_tags, crf_tags in zip(val_ds, y_val, crf_preds):
        words = ex["words"]
        gt = tags_to_schema(words, gt_tags)

        baseline_scores.append(score_example(baseline_extract(words), gt))
        crf_scores.append(score_example(tags_to_schema(words, crf_tags), gt))

    print("=== spaCy zero-shot baseline ===")
    print(json.dumps(aggregate(baseline_scores), indent=2))
    print("=== CRF ===")
    print(json.dumps(aggregate(crf_scores), indent=2))


if __name__ == "__main__":
    main()
