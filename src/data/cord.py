"""Load the token-level CORD NER dataset for CRF/NER training."""
from datasets import load_dataset

# Maps dataset tag suffix -> our flat schema field name, for the scalar
# (non-line-item) fields. Used when aggregating tagged tokens back into
# structured JSON at inference time.
TAG_TO_FIELD = {
    "sub_total.subtotal_price": "subtotal",
    "sub_total.tax_price": "tax",
    "sub_total.service_price": "service_charge",
    "sub_total.discount_price": "discount",
    "total.total_price": "total",
    "total.cashprice": "cash",
    "total.changeprice": "change",
}


def load_cord_split(split: str):
    """split: 'train', 'validation', or 'test'."""
    return load_dataset("katanaml/cord", split=split)


def get_label_names(ds) -> list[str]:
    return ds.features["ner_tags"].feature.names


def tags_to_schema(words: list[str], tags: list[str]) -> dict:
    """Aggregate per-token IO tags (e.g. CRF predictions or resolved ground
    truth) back into the flat extraction schema scored by src/eval.py."""
    groups = []  # consecutive same-tag token runs: (tag, [words])
    for w, t in zip(words, tags):
        if t == "O":
            continue
        if groups and groups[-1][0] == t:
            groups[-1][1].append(w)
        else:
            groups.append((t, [w]))

    result = {"line_items": [], **{field: None for field in TAG_TO_FIELD.values()}}
    current_item = None
    for tag, ws in groups:
        value = " ".join(ws)
        field = TAG_TO_FIELD.get(tag[2:])  # strip "I-" prefix
        if field is not None:
            result[field] = value
        elif tag == "I-menu.nm":
            current_item = {"name": value, "qty": None, "unit_price": None, "price": None}
            result["line_items"].append(current_item)
        elif current_item is not None and tag == "I-menu.cnt":
            current_item["qty"] = value
        elif current_item is not None and tag == "I-menu.price":
            current_item["price"] = value
        elif current_item is not None and tag == "I-menu.unitprice":
            current_item["unit_price"] = value
        # other menu.* subfields (sub_nm/sub_cnt/sub_price/discountprice/num/etc.)
        # aren't in the flat schema and are dropped here.

    return result


if __name__ == "__main__":
    ds = load_cord_split("train[:5]")
    labels = get_label_names(ds)
    for ex in ds:
        assert len(ex["words"]) == len(ex["ner_tags"]) == len(ex["bboxes"])
    print(f"OK: {len(ds)} examples, {len(labels)} tag classes")
    print(labels)
    ex = ds[0]
    for w, t in list(zip(ex["words"], ex["ner_tags"]))[:10]:
        print(repr(w), labels[t])

    words = "Subtotal 259,000 Bintang 1 59,000 Ades 1 10,000".split()
    tags = ["I-sub_total.subtotal_price"] * 2 + ["I-menu.nm"] + ["I-menu.cnt"] + ["I-menu.price"] \
        + ["I-menu.nm"] + ["I-menu.cnt"] + ["I-menu.price"]
    schema = tags_to_schema(words, tags)
    assert schema["subtotal"] == "Subtotal 259,000"
    assert len(schema["line_items"]) == 2
    assert schema["line_items"][0] == {"name": "Bintang", "qty": "1", "unit_price": None, "price": "59,000"}
    print("OK:", schema)
