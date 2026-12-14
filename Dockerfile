FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY best_v5.onnx detector.py app.py index.html ./

ENV PORT=7860
EXPOSE 7860

CMD ["python", "app.py"]
