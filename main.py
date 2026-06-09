import io
import pytesseract
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from PIL import Image, ImageFilter, ImageEnhance

app = FastAPI(title="OCR Server")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class OCRResult(BaseModel):
    text: str
    blocks: list[dict]


def preprocess(img: Image.Image) -> Image.Image:
    """Grayscale + mild sharpening for better OCR on receipts."""
    img = img.convert("L")
    img = ImageEnhance.Contrast(img).enhance(1.5)
    img = img.filter(ImageFilter.SHARPEN)
    return img


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ocr", response_model=OCRResult)
async def run_ocr(image: UploadFile = File(...)):
    if not image.content_type or not image.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    data = await image.read()
    pil_img = Image.open(io.BytesIO(data))
    processed = preprocess(pil_img)

    # PSM 6 = assume single uniform block of text (good for receipts)
    config = "--oem 3 --psm 6 -l por+eng"
    raw_text: str = pytesseract.image_to_string(processed, config=config)

    # Also get word-level data for confidence blocks
    df = pytesseract.image_to_data(
        processed, config=config, output_type=pytesseract.Output.DICT
    )

    blocks = []
    for i, word in enumerate(df["text"]):
        word = word.strip()
        if not word:
            continue
        conf = int(df["conf"][i])
        if conf < 0:
            continue
        blocks.append({"text": word, "confidence": round(conf / 100, 4)})

    return OCRResult(text=raw_text.strip(), blocks=blocks)
