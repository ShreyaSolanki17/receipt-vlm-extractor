"""Field-level scoring for predicted vs. ground-truth receipt extractions."""
import difflib
import re

SCALAR_FIELDS = ["subtotal", "tax", "service_charge", "discount", "total", "cash", "change"]


def _normalize_number(value) -> str:
    """Strip all separators, keeping just digits (both CORD's "." and generic
    "," are thousands separators here, not decimals — see receipts like
    "48.000" meaning 48000, not 48)."""
    if value is None:
        return ""
    return re.sub(r"[^\d]", "", str(value))


def _similarity(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def score_line_items(pred_items: list, gt_items: list) -> dict:
    pred_set = {(str(i.get("name", "")).strip().lower(), _normalize_number(i.get("price"))) for i in pred_items}
    gt_set = {(str(i.get("name", "")).strip().lower(), _normalize_number(i.get("price"))) for i in gt_items}
    matched = len(pred_set & gt_set)
    precision = matched / len(pred_set) if pred_set else (1.0 if not gt_set else 0.0)
    recall = matched / len(gt_set) if gt_set else (1.0 if not pred_set else 0.0)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def score_example(pred: dict, gt: dict) -> dict:
    field_scores = {}
    for field in SCALAR_FIELDS:
        p, g = _normalize_number(pred.get(field)), _normalize_number(gt.get(field))
        field_scores[field] = {"exact_match": p == g, "similarity": _similarity(p, g)}
    field_scores["line_items"] = score_line_items(pred.get("line_items", []), gt.get("line_items", []))
    return field_scores


def aggregate(all_scores: list[dict]) -> dict:
    result = {}
    for field in SCALAR_FIELDS:
        exact = [s[field]["exact_match"] for s in all_scores]
        sim = [s[field]["similarity"] for s in all_scores]
        result[field] = {"exact_match_rate": sum(exact) / len(exact), "avg_similarity": sum(sim) / len(sim)}
    f1s = [s["line_items"]["f1"] for s in all_scores]
    result["line_items"] = {"avg_f1": sum(f1s) / len(f1s)}
    return result


if __name__ == "__main__":
    pred = {"total": "48,000", "subtotal": "43,636", "line_items": [{"name": "Baso Bihun", "price": "43,636"}]}
    gt = {"total": "48.000", "subtotal": "43.636", "line_items": [{"name": "baso bihun", "price": "43.636"}]}
    scores = score_example(pred, gt)
    assert scores["total"]["exact_match"] is True
    assert scores["line_items"]["f1"] == 1.0
    print("OK:", scores)
