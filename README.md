# Speech Emotion Recognition (Wav2Vec2)

A multi-dataset Speech Emotion Recognition (SER) system built by fine-tuning **`facebook/wav2vec2-base`** directly on raw 16 kHz speech waveforms across four benchmark corpora harmonized into a unified **8-emotion taxonomy**.

## Highlights

- **End-to-End Representation Learning:** Learns acoustic and temporal cues directly from raw audio via `Wav2Vec2ForSequenceClassification` without manual MFCC/spectrogram feature engineering.
- **Unified Multi-Corpus Dataset (13,602 clips):** Combines **RAVDESS**, **TESS**, **CREMA-D**, and **SAVEE** with stratified 10% holdout splitting.
- **8 Emotion Classes:** `neutral`, `calm`, `happy`, `sad`, `angry`, `fear`, `disgust`, `surprise`.
- **Interactive Web App:** Includes a standalone [Gradio app](app.py) supporting both file upload and live microphone recording, demonstrated in [`demo.mp4`](demo.mp4).

---

## Pipeline Architecture

![Speech Emotion Recognition Pipeline](diagram-export-12-9-2025-6_58_01-pm.png)

- **Audio Preprocessing:** Resampled to **16 kHz** mono, padded or truncated to **2 seconds** (`32,000` samples), and normalized with `Wav2Vec2Processor`.
- **Training Configuration:** 10 epochs, AdamW, `learning_rate=2e-5`, batch size `8`, `warmup_steps=500`, `weight_decay=0.01`, and `EarlyStoppingCallback(patience=2)`.

---

## Dataset Breakdown

| Dataset | Train / Val Clips | Stratified Holdout (10%) | Total Clips |
| --- | ---: | ---: | ---: |
| **RAVDESS** | 2,592 | 288 | 2,880 |
| **TESS** | 2,520 | 280 | 2,800 |
| **CREMA-D** | 6,697 | 745 | 7,442 |
| **SAVEE** | 432 | 48 | 480 |
| **Total** | **12,241** | **1,361** | **13,602** |

---

## Evaluation Results

- **Best Validation Accuracy (Epoch 10):** **84.12%** (Weighted F1: `0.8400`)
- **Stratified Holdout Accuracy (1,361 files):** **83.61%** (Weighted Precision: `0.8366`, Recall: `0.8361`, Weighted F1: `0.8350`)

<details>
<summary>Per-Class Holdout Classification Report (1,361 samples)</summary>

| Emotion | Precision | Recall | F1-Score | Support |
| --- | ---: | ---: | ---: | ---: |
| `neutral` | 0.80 | 0.92 | 0.86 | 180 |
| `calm` | 0.91 | 0.84 | 0.88 | 38 |
| `happy` | 0.84 | 0.82 | 0.83 | 211 |
| `sad` | 0.77 | 0.76 | 0.77 | 211 |
| `angry` | 0.87 | 0.94 | 0.90 | 212 |
| `fear` | 0.81 | 0.79 | 0.80 | 213 |
| `disgust` | 0.85 | 0.74 | 0.79 | 211 |
| `surprise` | 0.95 | 0.95 | 0.95 | 85 |
| **Macro Avg** | **0.85** | **0.85** | **0.85** | **1,361** |

</details>

---

## Repository Structure

```text
.
├── app.py                                   # Standalone Gradio inference app
├── requirements.txt                         # Python dependencies
├── speech-emotion-recognition.ipynb         # Full training, holdout/external eval & plotting notebook
├── mini project research paper.pdf          # Research paper
├── diagram-export-12-9-2025-6_58_01-pm.png  # Pipeline workflow diagram
├── demo.mp4                                 # Gradio interface demo video
└── final 10 ep 84 estop/
    ├── model/config.json                    # Fine-tuned Wav2Vec2 model config
    └── processor/                           # Wav2Vec2Processor & tokenizer configs
```

> **Note on Model Weights:** `final 10 ep 84 estop/model/model.safetensors` (~361 MB) exceeds GitHub's 100 MB file limit and is excluded via `.gitignore`. To run `app.py` locally, place your trained `model.safetensors` inside `final 10 ep 84 estop/model/` (or attach/download it from GitHub Releases).

---

## Running Locally

```bash
pip install -r requirements.txt
python app.py
```

If your trained model directory is stored elsewhere, configure the paths via environment variables:

```bash
set SER_MODEL_DIR=path/to/model
set SER_PROCESSOR_DIR=path/to/processor
python app.py
```
