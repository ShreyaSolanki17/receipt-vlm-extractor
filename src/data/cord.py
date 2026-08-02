"""Load CORD-v2 and normalize its ground truth into the extraction target schema."""
import json

from datasets import load_dataset


def load_cord_split(split: str):
    """split: 'train', 'validation', or 'test'."""
    return load_dataset("naver-clova-ix/cord-v2", split=split)


def parse_ground_truth(ground_truth_json: str) -> dict:
    """Flatten CORD-v2's gt_parse into our target extraction schema.

    CORD-v2 has no vendor name / address / date fields, so the schema is
    scoped to what it actually labels: line items and totals.
    """
    gt = json.loads(ground_truth_json)["gt_parse"]

    menu = gt.get("menu", [])
    if isinstance(menu, dict):  # single-item receipts aren't wrapped in a list
        menu = [menu]
    line_items = [
        {
            "name": item.get("nm"),
            "qty": item.get("cnt"),
            "unit_price": item.get("unitprice"),
            "price": item.get("price"),
        }
        for item in menu
    ]

    sub_total = gt.get("sub_total", {})
    total = gt.get("total", {})

    return {
        "line_items": line_items,
        "subtotal": sub_total.get("subtotal_price"),
        "tax": sub_total.get("tax_price"),
        "service_charge": sub_total.get("service_price"),
        "discount": sub_total.get("discount_price"),
        "total": total.get("total_price"),
        "cash": total.get("cashprice"),
        "change": total.get("changeprice"),
    }


if __name__ == "__main__":
    ds = load_cord_split("train[:5]")
    for ex in ds:
        parsed = parse_ground_truth(ex["ground_truth"])
        assert parsed["line_items"], "expected at least one line item"
        assert parsed["total"] is not None, "expected a total"
    print(f"OK: parsed {len(ds)} examples")
    print(json.dumps(parsed, indent=2))
