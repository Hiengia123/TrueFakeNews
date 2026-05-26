# Fake News Detector

A production-ready full-stack AI application that classifies news articles as **Fake** or **True** using a fine-tuned BERT model.

## Architecture

```
.
├── backend/        FastAPI — REST API, DB persistence, ML serving
├── frontend/       React + Vite — UI with Chart.js visualisation
├── ml/             PyTorch BERT model, training scripts, inference wrapper
└── docker-compose.yml
```

## Quick Start

### 1. Copy environment variables
```bash
cp .env.example .env
# Edit .env and set a strong POSTGRES_PASSWORD
```

### 2. Copy model weights
```bash
# Place your trained weights in ml/weights/
cp c1_fakenews_weights.pt ml/weights/model_weights.pt
```

### 3. Run with Docker Compose
```bash
docker compose up --build
```

- Frontend → http://localhost
- Backend API → http://localhost:8000
- Swagger docs → http://localhost:8000/docs

---

## Development Setup

### Backend
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r backend/requirements.txt

uvicorn backend.app.main:app --reload
```

### Frontend
```bash
cd frontend
npm install
npm run dev                     # http://localhost:5173
```

---

## Train a New Model

```bash
python -m ml.training.train --epochs 2 --output model_weights.pt
```

Weights are saved to `ml/weights/model_weights.pt`.

---

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/predict` | Classify a news article |
| `POST` | `/api/v1/feedback` | Submit a correction |
| `GET` | `/api/v1/stats` | Dashboard statistics |
| `GET` | `/health` | Health check |

### Example `/predict` request
```json
POST /api/v1/predict
{ "text": "U.S. lawmakers question businessman at 2016 Trump Tower meeting" }
```
```json
{ "prediction": "True", "confidence": 0.9741 }
```
