"""Per-token feature extraction for the CRF tagger."""
import re

_MONEY_RE = re.compile(r"^-?\d[\d,.]*$")
_ALNUM_RE = re.compile(r"[^a-z0-9]")

# Tried as a fix for totals-block confusion (see results/confusion_matrix.json)
# but measured net negative: token micro F1 0.940->0.935, and even retuned
# c1/c2 only recovered to 0.936, plus it wiped out I-total.total_etc entirely.
# word.lower/-1:/+1: already capture most of this signal. Off by default;
# kept for anyone who wants to try a leaner version of the idea.
_TOTALS_CATEGORY_TOKENS = {
    "subtotal": {"subtotal", "sub"},
    "discount": {"discount", "disc"},
    "service": {"service", "svc", "chrg"},
    "tax": {"tax", "vat", "ppn", "pb1"},
    "cash": {"cash", "tunai"},
    "change": {"change", "kembali"},
    "credit": {"credit", "card", "kredit"},
    "emoney": {"emoney", "edc"},
    "qty": {"item", "qty"},
    "total": {"total", "due", "grand"},
}


def _normalize(word: str) -> str:
    return _ALNUM_RE.sub("", word.lower())


def _totals_keyword_hits(words: list[str]) -> list[tuple[int, str]]:
    """One (position, category) per keyword token found in the sequence.

    "Sub" immediately followed by "Total" is special-cased to "subtotal" so
    a two-token "Sub Total" isn't mistaken for the bare "total" keyword.
    """
    normed = [_normalize(w) for w in words]
    hits = []
    for j, tok in enumerate(normed):
        if tok == "total" and j > 0 and normed[j - 1] == "sub":
            hits.append((j, "subtotal"))
            continue
        for category, keywords in _TOTALS_CATEGORY_TOKENS.items():
            if tok in keywords:
                hits.append((j, category))
                break
    return hits


def _nearest_totals_keyword(hits: list[tuple[int, str]], i: int) -> tuple[str, int]:
    if not hits:
        return "none", 99
    pos, category = min(hits, key=lambda h: abs(h[0] - i))
    return category, abs(pos - i)


def word2features(
    words: list[str], bboxes: list[list[int]], i: int,
    use_bbox: bool = True, use_totals_kw: bool = False,
    totals_hits: list[tuple[int, str]] | None = None,
) -> dict:
    word = words[i]

    features = {
        "bias": 1.0,
        "word.lower": word.lower(),
        "word[-3:]": word[-3:],
        "word.isdigit": word.isdigit(),
        "word.is_money": bool(_MONEY_RE.match(word)),
        "word.isupper": word.isupper(),
        "word.istitle": word.istitle(),
        "word.len": len(word),
        "BOS": i == 0,
        "EOS": i == len(words) - 1,
    }

    if use_bbox:
        x0, y0, x1, _ = bboxes[i]
        doc_max_x = max(b[2] for b in bboxes)
        doc_max_y = max(b[3] for b in bboxes)
        features.update({
            "bbox.x0_rel": round(x0 / doc_max_x, 2),
            "bbox.y0_rel": round(y0 / doc_max_y, 2),
            "bbox.width": x1 - x0,
        })

    if i > 0:
        prev = words[i - 1]
        features.update({
            "-1:word.lower": prev.lower(),
            "-1:word.is_money": bool(_MONEY_RE.match(prev)),
        })
        if use_bbox:
            features["-1:same_line"] = abs(bboxes[i][1] - bboxes[i - 1][1]) < 10

    if i < len(words) - 1:
        nxt = words[i + 1]
        features.update({
            "+1:word.lower": nxt.lower(),
            "+1:word.is_money": bool(_MONEY_RE.match(nxt)),
        })
        if use_bbox:
            features["+1:same_line"] = abs(bboxes[i][1] - bboxes[i + 1][1]) < 10

    if use_totals_kw:
        hits = totals_hits if totals_hits is not None else _totals_keyword_hits(words)
        category, dist = _nearest_totals_keyword(hits, i)
        features["totals_kw.category"] = category
        features["totals_kw.dist_bucket"] = (
            "0" if dist == 0 else "1-2" if dist <= 2 else "3-5" if dist <= 5 else "6+"
        )

    return features


def sent2features(
    words: list[str], bboxes: list[list[int]],
    use_bbox: bool = True, use_totals_kw: bool = False,
) -> list[dict]:
    hits = _totals_keyword_hits(words) if use_totals_kw else None
    return [
        word2features(words, bboxes, i, use_bbox, use_totals_kw, hits)
        for i in range(len(words))
    ]


if __name__ == "__main__":
    words = ["Sub", "Total", "334,000", "Cash", "350,000"]
    bboxes = [[10, 100, 40, 120], [45, 100, 90, 120], [95, 100, 150, 120],
              [10, 130, 50, 150], [55, 130, 110, 150]]
    feats = sent2features(words, bboxes)
    assert feats[1]["word.is_money"] is False
    assert feats[0]["+1:same_line"] is True
    assert feats[0]["BOS"] is True and feats[-1]["EOS"] is True
    assert "totals_kw.category" not in feats[2]  # off by default

    kw_feats = sent2features(words, bboxes, use_totals_kw=True)
    assert kw_feats[2]["totals_kw.category"] == "subtotal"  # nearer "Total" (of "Sub Total") than "Cash"
    assert kw_feats[2]["totals_kw.dist_bucket"] == "1-2"
    assert kw_feats[4]["totals_kw.category"] == "cash"
    assert kw_feats[4]["totals_kw.dist_bucket"] == "1-2"  # "350,000" is 1 token after "Cash"
    print("OK:", feats)
