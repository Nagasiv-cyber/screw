---
title: Set Screw Counter v5
emoji: 🔩
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Set Screw Counter v5 (Cloud Docker App)

Lightweight ONNX Runtime (`best_v5.onnx`) + OpenCV web app with browser camera (`getUserMedia`) and photo upload counting.

## Local Docker Run
```bash
docker build -t screw-counter-v5 .
docker run -p 7860:7860 screw-counter-v5
```
Open `http://localhost:7860`.
