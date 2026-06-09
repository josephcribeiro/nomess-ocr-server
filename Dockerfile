FROM python:3.11-slim

WORKDIR /app

# System deps for PaddleOCR / OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    wget \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download PaddleOCR models so cold starts are fast
RUN python - <<'EOF'
from paddleocr import PaddleOCR
PaddleOCR(use_angle_cls=True, lang="latin", use_gpu=False, show_log=False)
EOF

COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
