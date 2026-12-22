# Python 3.15は使えない: easyocr依存のscikit-imageにcp315ホイールが無く
# sdistビルドに落ちる（ネネロボ本家で2026-12-17確認）。3.14を使う。
FROM python:3.14-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libtesseract5 \
        libleptonica-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /usr/src/app
COPY requirements.txt ./

# torch/torchvision は CPU 専用ホイールを使う（PyPI通常版のCUDA一式を入れない）。
# --extra-index-url にすること: --index-url だけだと依存パッケージまで
# pytorch の index から探しに行って失敗する（ネネロボ本家で確認済み）。
RUN pip install --no-cache-dir numpy==2.5.5 && \
    pip install --no-cache-dir \
        torch==2.15.0+cpu torchvision==0.29.2+cpu \
        --extra-index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

COPY result-calc.py ./

ENV PORT=5000
EXPOSE 5000
CMD ["python", "result-calc.py"]
