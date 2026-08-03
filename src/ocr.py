"""Wrap pytesseract to produce word + bbox output matching the CORD token format."""
import shutil
from pathlib import Path

import pytesseract
from PIL import Image

# ponytail: pytesseract expects the tesseract binary on PATH; the winget
# install didn't add it there in this environment, so fall back to the
# default Windows install location if PATH lookup fails.
_DEFAULT_WIN_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
if shutil.which("tesseract") is None and _DEFAULT_WIN_PATH.exists():
    pytesseract.pytesseract.tesseract_cmd = str(_DEFAULT_WIN_PATH)


def image_to_words(image: Image.Image) -> tuple[list[str], list[list[int]]]:
    """Run OCR and return (words, bboxes), bboxes as [x0, y0, x1, y1] pixels."""
    data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
    words, bboxes = [], []
    for i, text in enumerate(data["text"]):
        text = text.strip()
        if not text:
            continue
        x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
        words.append(text)
        bboxes.append([x, y, x + w, y + h])
    return words, bboxes


if __name__ == "__main__":
    from PIL import ImageDraw

    img = Image.new("RGB", (300, 60), "white")
    ImageDraw.Draw(img).text((10, 20), "Total 48,000", fill="black")
    words, bboxes = image_to_words(img)
    assert words, "expected OCR to detect at least one word"
    assert len(words) == len(bboxes)
    print("OK:", list(zip(words, bboxes)))
