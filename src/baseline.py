"""Zero-shot receipt field extraction using spaCy's pretrained NER.

This is the off-the-shelf comparison point for the trained CRF, not a real
extractor: spaCy's en_core_web_sm has no concept of "subtotal" vs "total" and
no line-item category at all. It pairs whatever MONEY/CARDINAL entities it
finds with the nearest preceding keyword to guess field roles, and leaves
line_items empty outright. Expected to score poorly - that's the point.
"""
import re

import spacy

_NLP = spacy.load("en_core_web_sm")
_NUM_ENT_LABELS = {"MONEY", "CARDINAL"}

# Checked in order; subtotal/discount/etc before bare "total" so "sub total"
# isn't swallowed by the generic total keyword. Matched spans are consumed
# so a later field can't re-match the same keyword occurrence.
FIELD_KEYWORDS = [
    ("subtotal", ("subtotal", "sub total")),
    ("discount", ("discount",)),
    ("service_charge", ("service", "svc")),
    ("tax", ("tax", "vat", "ppn", "pb1")),
    ("cash", ("cash", "tunai")),
    ("change", ("change", "kembali")),
    ("total", ("grand total", "total due", "total", "due")),
]


def extract(words: list[str]) -> dict:
    text = " ".join(words)
    doc = _NLP(text)
    candidates = sorted(
        (e for e in doc.ents if e.label_ in _NUM_ENT_LABELS),
        key=lambda e: e.start_char,
    )

    result = {
        "line_items": [],
        "subtotal": None, "tax": None, "service_charge": None,
        "discount": None, "total": None, "cash": None, "change": None,
    }

    mask = list(text.lower())
    for field, keywords in FIELD_KEYWORDS:
        for kw in keywords:
            m = re.search(r"\b" + re.escape(kw) + r"\b", "".join(mask))
            if not m:
                continue
            start, end = m.span()
            mask[start:end] = " " * (end - start)
            nxt = next((c for c in candidates if c.start_char >= end), None)
            if nxt is not None:
                result[field] = nxt.text
            break

    return result


if __name__ == "__main__":
    words = "Subtotal 334,000 Total 334,000 CASH 350,000 CHANGE -16,000".split()
    out = extract(words)
    assert out["subtotal"] == "334,000"
    assert out["total"] == "334,000"
    assert out["cash"] == "350,000"
    assert out["change"] is None  # spaCy doesn't tag "-16,000" as an entity at all
    assert out["line_items"] == []
    print("OK:", out)
