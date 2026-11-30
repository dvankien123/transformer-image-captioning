# Transfomer Image Captioning (ViT-B/16 + Transformer Decoder)

An automatic **Image Captioning** system combining **Explainable AI** via **Visual Cross-Attention** visualization and next-word probability distributions, consisting of a Deep Learning model core (**PyTorch**), a REST API service (**FastAPI**), and a Desktop application (**PySide6**).

---

## Table of Contents

- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Evaluation Results](#evaluation-results)
- [Directory Structure](#directory-structure)
- [Environment Setup](#environment-setup)
- [Usage Guide](#usage-guide)
- [Configuration](#configuration)
- [API Documentation](#api-documentation)
- [Model Training & Evaluation](#model-training--evaluation)
- [Testing](#testing)
- [Internal References](#internal-references)

---

## Key Features

- **Pure Transformer Architecture**:
  - **Encoder**: `ViT-B/16` (pretrained on ImageNet-1K, frozen weights) extracts 197 tokens (`[CLS]` + 196 patch tokens of size $16 \times 16$) and projects from 768 to `d_model = 512`.
  - **Decoder**: 3-layer Transformer Decoder (`nhead = 8`, `dim_feedforward = 2048`, `GELU`, `dropout = 0.1`) with **Masked Self-Attention**, **Multi-Head Cross-Attention**, and **Weight Tying** between Word Embedding and the output layer.
- **Explainable AI**:
  - Visualizes **Cross-Attention** heatmaps for each generated word.
  - Displays caption candidates from **Beam Search** (default `beam_size = 3`, `length_penalty_alpha = 0.6`) and top next-word probability distributions (*Why This Word*).
- **Reliable & Safe FastAPI Backend**:
  - Manages model lifecycle via `lifespan`, running inference outside the event loop (`run_in_threadpool`).
  - Limits concurrency using `asyncio.Semaphore` and queue timeout (returns HTTP `429` when overloaded).
  - **Degraded Mode**: If a checkpoint is missing, the server still starts to serve `/health` and `/api/history`, while returning HTTP `503` on `/ready` and `/api/upload`.
  - Stores inference history and original images in **SQLite** (`caption_history.db`) via SQLAlchemy.
- **PySide6 Desktop Application (*Att Captioner*)**:
  - Intuitive 3-column UI: Image drag-and-drop & history (left), Caption results & Attentions heatmap (center), Alternative captions list & per-token probability analysis (right).
  - Automatically starts the local backend (`http://127.0.0.1:8000`) if it is not already running.

---

## System Architecture

```text
┌──────────────────────────────────────────────────────────┐
│            Desktop Client (PySide6 / Qt)                 │
│  DropZone │ CaptionResults │ AttentionsView │ History    │
└────────────────────────────┬─────────────────────────────┘
                             │ HTTP Multipart / JSON
                             ▼
┌──────────────────────────────────────────────────────────┐
│                FastAPI Backend Service                   │
│  - Lifespan Model Loader & Degraded Mode Protection      │
│  - Concurrency Semaphore & Queue Timeout (HTTP 429)      │
│  - Image Validation (Format, Size, Pixel Limit)          │
│  - SQLite History Store (SQLAlchemy)                     │
└────────────────────────────┬─────────────────────────────┘
                             │ PyTorch Inference
                             ▼
┌──────────────────────────────────────────────────────────┐
│      Core ML Engine (src/)                               │
│  ViT-B/16 (Frozen) -> Linear(768->512)                   │
│  -> 3-Layer Transformer Decoder -> Beam / Greedy Search  │
└──────────────────────────────────────────────────────────┘
```

---

## Evaluation Results

Summarized from [`EVALUATION.md`](EVALUATION.md) with evaluation settings `beam_size=3`, `length_penalty_alpha=0.6`, `max_len=30`, image size `224x224`:

| Round | Model | Training Data | Decoding | Evaluation Set | BLEU-1 | BLEU-4 | METEOR | ROUGE-L | CIDEr |
| :---: | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | ResNet50 + LSTM | Flickr30k | Greedy | Flickr30k val (1,014) | 0.6163 | 0.1903 | 0.1931 | 0.4775 | 0.3701 |
| 2 | ResNet50 + LSTM | Flickr30k | Beam Search | Flickr30k val (1,014) | 0.6563 | 0.2210 | 0.1969 | 0.4913 | 0.4263 |
| 3 | ResNet50 + LSTM + Cross-Attention | Flickr30k | Beam Search | Flickr30k val (1,014) | 0.6838 | 0.2451 | 0.2067 | 0.5023 | 0.5003 |
| 4 | ViT-B/16 + Transformer (3L, 8H) | Flickr30k | Beam Search | Flickr30k val (1,014) | 0.6842 | 0.2521 | 0.2181 | 0.5143 | 0.5350 |
| 5 | ViT-B/16 + Transformer (3L, 8H) | Flickr30k + MS COCO | Beam Search | MS COCO val (5,000) | **0.7397** | **0.3074** | **0.2630** | **0.5610** | **0.9953** |

> Note: Round 5 was evaluated on the **MS COCO** validation set (5,000 images), so it cannot be directly compared 1-to-1 with Rounds 1–4 on Flickr30k.

---

## Directory Structure

```text
image-captioning/
├── backend/                    # FastAPI REST API Service
│   ├── core/                   # Pydantic settings (config.py), SQLite DB, Logger
│   ├── models/                 # SQLAlchemy ORM model (caption_record.py)
│   ├── routers/                # API endpoints (/api/upload, /api/history, ...)
│   ├── services/               # CaptionModelService (checkpoint loading & inference)
│   └── main.py                 # FastAPI app initialization & lifespan
├── frontend/                   # PySide6 Desktop Application
│   ├── assets/                 # Sample images and UI resources
│   ├── components/             # DropZone, CaptionView, AttentionsView, RightPanel, Sidebar
│   ├── icon/                   # Application icons
│   ├── api_client.py           # HTTP client & local backend auto-start
│   ├── main_window.py          # 3-column main window
│   ├── motion.py               # UI motion effects
│   ├── styles.py               # QSS stylesheet
│   └── main.py                 # PySide6 entrypoint
├── src/                        # Core Machine Learning Library
│   ├── beam_search.py          # Beam Search algorithm with length penalty
│   ├── dataset.py              # PyTorch Dataset & collate_fn for COCO
│   ├── decoder.py              # 3-layer Transformer Decoder
│   ├── encoder.py              # ViT-B/16 Feature Extractor
│   ├── evaluation.py           # Evaluation pipeline for BLEU, METEOR, ROUGE-L, CIDEr
│   ├── metrics.py              # Wrapper for pycocoevalcap
│   ├── model.py                # CaptionModel integrating Encoder + Decoder
│   ├── predict.py              # Standalone inference function
│   ├── train.py                # Training loop, checkpointing & early stopping
│   ├── transform.py            # Image preprocessing & augmentation
│   ├── utils.py                # Load/save checkpoint, config, vocab, early stopping
│   └── vocabulary.py           # Vocabulary management (NLTK tokenizer)
├── notebooks/                  # Jupyter Notebooks (EDA, split data, build vocab, train, eval, demo)
├── checkpoints/                # Model weights storage (.pth)
├── data/                       # COCO 2017 data, splits (.json), and vocab.pickle
├── logs/                       # Backend & autostart log files
├── test/                       # Unit & integration tests (test_upload.py, test_frontend.py)
├── config.yaml                 # Model training & evaluation configuration
├── requirements.txt            # Python dependencies
├── run_frontend.bat            # Quick-start script for Frontend on Windows
└── EVALUATION.md               # Evaluation results report across experiment rounds
```
---

## Configuration

### Backend Configuration (`.env` / Environment Variables)

Runtime parameters are managed in [`backend/core/config.py`](backend/core/config.py) via `pydantic-settings` and can be overridden using a `.env` file in the root directory:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_CHECKPOINT` | `checkpoints/best_model.pth` | Path to the PyTorch checkpoint file |
| `DECODING_METHOD` | `beam` | Decoding strategy: `beam` or `greedy` |
| `BEAM_SIZE` | `3` | Beam Search width (`1`–`10`) |
| `BEAM_LENGTH_PENALTY_ALPHA` | `0.6` | Length penalty factor for Beam Search |
| `MAX_CAPTION_LENGTH` | `30` | Maximum caption length |
| `IMAGE_SIZE` | `224` | Input image size for ViT |
| `MAX_FILE_SIZE_MB` | `10` | Maximum uploaded image file size (MB) |
| `MAX_IMAGE_PIXELS` | `20000000` | Maximum number of image pixels (20 MP) |
| `MAX_CONCURRENT_INFERENCES` | `1` | Maximum number of concurrent inference tasks |
| `INFERENCE_QUEUE_TIMEOUT_SECONDS` | `30` | Queue wait timeout before returning HTTP `429` |
| `HISTORY_MAX_LIMIT` | `100` | Maximum number of history records stored in SQLite |

### Training & Evaluation Configuration (`config.yaml`)

The [`config.yaml`](config.yaml) file configures COCO 2017 data paths, vocabulary (`data/processed/vocab.pickle`), model hyperparameters (`d_model: 512`, `nhead: 8`, `num_decoder_layers: 3`, `dim_feedforward: 2048`, `tie_weights: true`), training parameters (`batch_size: 64`, `lr: 0.0003`, `epochs: 30`, `early_stopping_patience: 5`), and evaluation settings (`method: beam`, `beam_size: 3`).

---

## API Documentation

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /` | Basic information and paths to main endpoints |
| `GET /health` | Check if the FastAPI process is running |
| `GET /ready` | Check model load status, device (`cpu`/`cuda`), and decoding method (returns `503` if in degraded mode) |
| `POST /api/upload` | Upload an image (`JPEG`, `PNG`, `WebP`) to generate a caption. Include form field `show_attention=true` to also receive base64 JPEG cross-attention heatmaps and token probability information |
| `GET /api/history?limit=100&offset=0` | Retrieve caption history list with base64 thumbnail images |
| `GET /api/history/{record_id}` | Retrieve detailed results (caption, candidates, attention) for a history record |
| `GET /api/history/{record_id}/image` | Download the saved original image of a history record |
| `POST /api/history/{record_id}/regenerate` | Re-run inference (with attention) for an existing history record |

Example response from `POST /api/upload` when `show_attention=true`:

```json
{
  "status": "success",
  "data": {
    "id": 1,
    "original_filename": "dog.jpg",
    "caption": "a dog is running",
    "created_at": "2026-11-30T01:50:00+00:00",
    "has_image": true,
    "candidates": [],
    "attention": {
      "method": "cross_attention",
      "steps": [
        {
          "word": "a",
          "image": "data:image/jpeg;base64,..."
        }
      ]
    }
  }
}
```
---

## UI Demo

![alt text](images/ui1.png)

![alt text](images/ui2.png)
