FROM python:3.13-slim

# LightGBM が並列計算に使うライブラリ
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# API の動作に必要なのは、特徴量の作り方・設定・学習済みモデルだけ
COPY src/api.py src/config.py src/features.py src/
COPY models/ models/

EXPOSE 8000
CMD ["uvicorn", "api:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
