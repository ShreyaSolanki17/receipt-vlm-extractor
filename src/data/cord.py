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
