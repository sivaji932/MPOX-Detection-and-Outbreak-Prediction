# Integrated Mpox Detection and Outbreak Prediction

This project combines skin lesion image classification with regional outbreak risk estimation in a lightweight web application. It uses an EfficientNet-based ONNX model to classify six skin conditions and an LSTM-based ONNX model to estimate regional Monkeypox risk.

The codebase is organized as a straightforward portfolio demo with a FastAPI backend and a React frontend.

## How It Works

1. Upload a skin lesion image, capture a photo from your camera or choose one of the built-in sample images.
2. Images larger than 1 MB are compressed automatically in the browser before upload and files over 8 MB are rejected.
3. The FastAPI backend runs inference against the preloaded EfficientNet ONNX model to classify the image into one of six classes: Monkeypox, Chickenpox, Cowpox, HFMD, Measles or Healthy.
4. When Monkeypox is detected and historical data is available for the selected country, the LSTM ONNX model estimates the regional outbreak risk as Low, Medium or High. Dataset coverage for outbreak modeling runs through February 2025.

## Project Structure

- `backend/` — FastAPI application, ONNX Runtime inference logic and Python dependencies
- `frontend/` — React + Vite interface, styles and sample class images
- `models/` — Pre-converted ONNX models (`hybrid_model.onnx` and `mpox_lstm_model.onnx`) along with pickled preprocessing artifacts

## Local Setup

### Prerequisites

- Python 3.10 (recommended for `onnxruntime` wheel compatibility)
- Node.js 18 or newer

### 1. Start the Backend

From the `backend/` directory:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements_runtime.txt
uvicorn app:app --reload --port 8000
```

### 2. Start the Frontend

From the `frontend/` directory:

```powershell
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

## API Endpoints

Swagger UI, ReDoc and the OpenAPI schema are disabled by default for deployment.

- `GET /health` — Returns service status and confirms models are loaded
- `GET /countries` — Returns the supported country and region list
- `POST /predict` — Runs the combined disease classification and outbreak risk pipeline
- `POST /predict/disease` — Runs only the EfficientNet image classification model
- `POST /predict/outbreak` — Runs only the LSTM regional outbreak risk model

## Deploying to Render

### Backend (Web Service)

- **Python Version:** Set the `PYTHON_VERSION` environment variable in Render to `3.10.15` (or add a `.python-version` file)
- **Build Command:** `pip install -r backend/requirements_runtime.txt`
- **Start Command:** `uvicorn app:app --app-dir backend --host 0.0.0.0 --port $PORT`
- **Environment Variables:** Set `CORS_ORIGINS` to your deployed frontend URL

### Frontend (Static Site)

- **Root Directory:** `frontend`
- **Build Command:** `npm install && npm run build`
- **Publish Directory:** `dist`
- **Environment Variables:** Set `VITE_API_URL` to your deployed backend URL

Note that free-tier Render services spin down after inactivity, so the first request may take a few extra seconds while the server wakes up.

## Disclaimer

This application is an academic demonstration and is not intended for medical diagnosis or clinical decision-making.
