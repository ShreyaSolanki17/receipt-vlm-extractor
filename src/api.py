"""FastAPI endpoint: upload a receipt image, get structured JSON back.

Run with: uvicorn src.api:app --reload
Requires a trained model first: python -m scripts.train_crf
"""
import io

import joblib
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from src.data.cord import tags_to_schema
from src.features import sent2features
from src.ocr import image_to_words
from scripts.train_crf import MODEL_PATH

app = FastAPI(title="Receipt Extractor")
_crf = None


def get_crf():
    global _crf
    if _crf is None:
        if not MODEL_PATH.exists():
            raise HTTPException(500, f"No trained model at {MODEL_PATH}. Run `python -m scripts.train_crf` first.")
        _crf = joblib.load(MODEL_PATH)
    return _crf


@app.post("/extract")
async def extract(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Uploaded file isn't a valid image")

    words, bboxes = image_to_words(image)
    if not words:
        raise HTTPException(400, "No text detected in image")

    crf = get_crf()
    tags = crf.predict_single(sent2features(words, bboxes))
    return tags_to_schema(words, tags)
