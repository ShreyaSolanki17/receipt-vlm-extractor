"""Per-token feature extraction for the CRF tagger."""
import re

_MONEY_RE = re.compile(r"^-?\d[\d,.]*$")


def word2features(words: list[str], bboxes: list[list[int]], i: int, use_bbox: bool = True) -> dict:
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

    return features


def sent2features(words: list[str], bboxes: list[list[int]], use_bbox: bool = True) -> list[dict]:
    return [word2features(words, bboxes, i, use_bbox) for i in range(len(words))]


if __name__ == "__main__":
    words = ["Total", "334,000"]
    bboxes = [[10, 100, 60, 120], [70, 100, 150, 120]]
    feats = sent2features(words, bboxes)
    assert feats[1]["word.is_money"] is True
    assert feats[0]["+1:same_line"] is True
    assert feats[0]["BOS"] is True and feats[1]["EOS"] is True
    print("OK:", feats)
