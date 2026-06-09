import io
import base64
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np

app = FastAPI(title="OCR Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST"],
    allow_headers=["*"],
)

ocr = PaddleOCR(use_angle_cls=True, lang="latin", use_gpu=False, show_log=False)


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

    result = ocr.ocr(img_array, cls=True)

    blocks = []
    lines = []

    if result and result[0]:
        for line in result[0]:
            box, (text, confidence) = line
            blocks.append({"text": text, "confidence": round(float(confidence), 4)})
            lines.append(text)

    return OCRResult(text="\n".join(lines), blocks=blocks)
