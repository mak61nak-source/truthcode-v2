# VTU Mini-Project Synopsis (Revised v2)

**Project Title:** TruthCode: Deep Learning-Based Single-Image Tamper, Morphing, and AI-Generation Detection System

## Abstract
With the rapid proliferation of image editing software and generative diffusion/GAN models, single images circulated on social media can be seamlessly spliced, morphed, or synthesized from scratch without any accessible reference original. Existing verification workflows often require two inputs—an authenticated original and a suspect copy—which is impractical when a reader only possesses a single suspicious file.

This project presents **TruthCode v2**, a deployed, single-upload AI image forensics platform. A user uploads a single image (`JPG`, `PNG`, or `WEBP`), and a **Dual-Branch Deep Neural Network (EfficientNet-B0 over RGB spatial features and Error Level Analysis compression residuals)** trained on **CASIA v2.0** (authentic vs. spliced/morphed) and **CIFAKE** (real vs. AI-generated) classifies the image into three categories: **Authentic**, **Morphed / Tampered**, or **AI-Generated**. Alongside the trained classifier, the system computes an **Error Level Analysis (ELA)** heatmap, a **high-pass noise residual localization overlay** with bounding boxes around suspicious regions, a **2D FFT frequency-spectrum artifact score**, and **EXIF/software metadata inspection**, exporting a structured PDF forensic dossier. The complete system is containerized with Docker and deployed on Hugging Face Spaces for live demonstration.

## Key Improvements Addressing Guide Review
1. **Single-Image Input Only:** Eliminates the two-file publisher-vs-reader comparison dependency. Only one suspect image needs to be uploaded.
2. **Trained Deep Learning Classifier:** Uses a trained 3-class Dual-Branch EfficientNet-B0 (RGB + ELA) exported to ONNX, evaluated with Confusion Matrix, Precision, Recall, F1-score, and training/validation curves on CASIA v2.0 + CIFAKE.
3. **Explainable Visual Forensics:** Generates ELA heatmaps, spatial noise-anomaly bounding boxes, 2D FFT spectral metrics, and EXIF metadata checks rather than an opaque black-box label.
4. **Live Cloud Deployment:** Packaged as a single-container Docker app (React + TypeScript + FastAPI + ONNX Runtime) deployed on Hugging Face Spaces (`port 7860`).
