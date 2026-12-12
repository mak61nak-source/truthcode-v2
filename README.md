---
title: TruthCode Forensic AI
emoji: 🔍
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# TruthCode v2 — Single-Image AI & Tamper Forensics

TruthCode v2 analyzes a **single uploaded image** (`JPG`, `PNG`, `WEBP`) and classifies it into:
1. **Authentic** (unmodified camera / press photograph)
2. **Morphed / Tampered** (spliced, copy-move edited, or re-saved manipulation)
3. **AI-Generated** (synthetic diffusion or GAN generation)

## Architecture
- **Dual-Branch Deep Forensic Model (`v2/ml/`):** EfficientNet-B0 over RGB + Error Level Analysis (ELA) channels, trained on **CASIA v2.0** (Authentic vs. Morphed) and **CIFAKE** (Real vs. AI-Generated), exported to **ONNX** (`v2/ml/artifacts/truthcode_forensic_v2.onnx`).
- **Signal Forensics (`v2/backend/app/forensics/`):** Real JPEG Error Level Analysis (ELA) heatmap, high-pass noise residual anomaly map with localized bounding boxes, 2D FFT spectral falloff score, EXIF/software metadata inspection, and SHA-256 fingerprint.
- **Frontend (`v2/frontend/`):** React, TypeScript, Tailwind CSS (Vite) served as a single unified deployment on port `7860`.

## Quick Start (Local Dev)

### 1. Backend
```powershell
cd "C:\Users\MAAZ\OneDrive\Desktop\truthcode-antigravity\v2\backend"
python -m pip install -r requirements-local.txt
python -m uvicorn app.main:app --reload --port 8001
```

### 2. Frontend
```powershell
cd "C:\Users\MAAZ\OneDrive\Desktop\truthcode-antigravity\v2\frontend"
npm install
npm run dev
```
Open `http://localhost:5174`.

## Deploying to Hugging Face Spaces (Free Live URL)
1. Create a new Space on `https://huggingface.co/new-space` and choose **Docker** as the SDK.
2. Upload the contents of the `v2/` directory (including `Dockerfile`, `README.md`, `backend/`, `frontend/`, and `ml/`).
3. Hugging Face automatically builds `v2/Dockerfile` and serves the live app on port `7860`.
4. After running `v2/ml/train_truthcode_forensics.ipynb` in Google Colab or Kaggle, place the exported `truthcode_forensic_v2.onnx` and `metrics.json` inside `v2/ml/artifacts/` and push to update the Space.
