"""Field-level comparison: spaCy zero-shot baseline vs. trained CRF."""
import json
from pathlib import Path

from src.baseline import extract as baseline_extract
from src.data.cord import load_cord_split, tags_to_schema
from src.eval import aggregate, score_example
from scripts.train_crf import build_dataset, train_crf

RESULTS_PATH = Path(__file__).resolve().parent.parent / "results" / "field_eval.json"


def main():
    X_train, y_train = build_dataset("train")
    X_val, y_val = build_dataset("validation")
    crf = train_crf(X_train, y_train)
    crf_preds = crf.predict(X_val)

    val_ds = load_cord_split("validation")

    baseline_scores, crf_scores = [], []
    for ex, gt_tags, crf_tags in zip(val_ds, y_val, crf_preds):
        words = ex["words"]
        gt = tags_to_schema(words, gt_tags)

        baseline_scores.append(score_example(baseline_extract(words), gt))
        crf_scores.append(score_example(tags_to_schema(words, crf_tags), gt))

    results = {
        "baseline": aggregate(baseline_scores),
        "crf": aggregate(crf_scores),
    }

    print("=== spaCy zero-shot baseline ===")
    print(json.dumps(results["baseline"], indent=2))
    print("=== CRF ===")
    print(json.dumps(results["crf"], indent=2))

    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nWrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
