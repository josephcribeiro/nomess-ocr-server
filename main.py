import io
import os
import easyocr
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image
import numpy as np

app = FastAPI(title="OCR Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

# Initialise once at startup — loads models into memory
reader = easyocr.Reader(["pt", "en"], gpu=False, verbose=False)


class OCRResult(BaseModel):
    text: str
    blocks: list[dict]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ocr", response_model=OCRResult)
async def run_ocr(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await image.read()
    pil_img = Image.open(io.BytesIO(data)).convert("RGB")
    img_array = np.array(pil_img)

    results = reader.readtext(img_array, detail=1, paragraph=False)

    blocks = []
    lines = []

    for (_, text, confidence) in results:
        text = text.strip()
        if not text:
            continue
        blocks.append({"text": text, "confidence": round(float(confidence), 4)})
        lines.append(text)

    return OCRResult(text="\n".join(lines), blocks=blocks)
