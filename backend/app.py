import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = (
    BASE_DIR.parent / "models"
    if (BASE_DIR.parent / "models").exists()
    else BASE_DIR / "models"
)

MAX_IMAGE_BYTES = 8 * 1024 * 1024  # 8 MB
ALLOWED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
    ".avif",
    ".jfif",
    ".pjpeg",
    ".pjp",
    ".dib",
    ".ico",
}

COUNTRIES = [
    "Africa",
    "Andorra",
    "Angola",
    "Argentina",
    "Aruba",
    "Asia",
    "Australia",
    "Austria",
    "Azerbaijan",
    "Bahamas",
    "Bahrain",
    "Barbados",
    "Belgium",
    "Benin",
    "Bermuda",
    "Bolivia",
    "Bosnia and Herzegovina",
    "Brazil",
    "Bulgaria",
    "Burundi",
    "Cambodia",
    "Cameroon",
    "Canada",
    "Central African Republic",
    "Chile",
    "China",
    "Colombia",
    "Congo",
    "Costa Rica",
    "Cote d'Ivoire",
    "Croatia",
    "Cuba",
    "Curacao",
    "Cyprus",
    "Czechia",
    "Democratic Republic of Congo",
    "Denmark",
    "Dominican Republic",
    "Ecuador",
    "Egypt",
    "El Salvador",
    "Estonia",
    "Europe",
    "Finland",
    "France",
    "Gabon",
    "Georgia",
    "Germany",
    "Ghana",
    "Gibraltar",
    "Greece",
    "Greenland",
    "Guadeloupe",
    "Guam",
    "Guatemala",
    "Guinea",
    "Guyana",
    "Honduras",
    "Hungary",
    "Iceland",
    "India",
    "Indonesia",
    "Iran",
    "Ireland",
    "Israel",
    "Italy",
    "Jamaica",
    "Japan",
    "Jordan",
    "Kenya",
    "Kosovo",
    "Laos",
    "Latvia",
    "Lebanon",
    "Liberia",
    "Lithuania",
    "Luxembourg",
    "Malaysia",
    "Malta",
    "Martinique",
    "Mauritius",
    "Mexico",
    "Moldova",
    "Monaco",
    "Montenegro",
    "Morocco",
    "Mozambique",
    "Nepal",
    "Netherlands",
    "New Caledonia",
    "New Zealand",
    "Nigeria",
    "North America",
    "Norway",
    "Oceania",
    "Oman",
    "Pakistan",
    "Panama",
    "Paraguay",
    "Peru",
    "Philippines",
    "Poland",
    "Portugal",
    "Qatar",
    "Romania",
    "Russia",
    "Rwanda",
    "Saint Martin (French part)",
    "San Marino",
    "Saudi Arabia",
    "Serbia",
    "Sierra Leone",
    "Singapore",
    "Slovakia",
    "Slovenia",
    "South Africa",
    "South America",
    "South Sudan",
    "Spain",
    "Sri Lanka",
    "Sudan",
    "Sweden",
    "Switzerland",
    "Thailand",
    "Trinidad and Tobago",
    "Turkey",
    "Uganda",
    "Ukraine",
    "United Arab Emirates",
    "United Kingdom",
    "United States",
    "Uruguay",
    "Venezuela",
    "Vietnam",
    "Zambia",
    "Zimbabwe",
]

CLASS_NAMES = ["Chickenpox", "Cowpox", "HFMD", "Healthy", "Measles", "Monkeypox"]
DEFAULT_CONFIDENCE_THRESHOLD = 0.80
COUNTRY_LOOKUP = {country.casefold(): country for country in COUNTRIES}


def normalize_country_name(country_name: str) -> str:
    normalized = (country_name or "").strip()
    if not normalized:
        return ""
    return COUNTRY_LOOKUP.get(normalized.casefold(), normalized)


# ---------------------------------------------------------------------------
# Model loading (loaded once at startup via FastAPI lifespan)
# ---------------------------------------------------------------------------
def load_artifacts() -> dict:
    onnx_dir = MODELS_DIR / "onnx"
    image_onnx_path = onnx_dir / "hybrid_model.onnx"
    lstm_onnx_path = onnx_dir / "mpox_lstm_model.onnx"

    if not (image_onnx_path.exists() and lstm_onnx_path.exists()):
        raise RuntimeError(
            "ONNX models not found. Expected: "
            f"{image_onnx_path} and {lstm_onnx_path}."
        )

    image_sess = ort.InferenceSession(
        str(image_onnx_path), providers=["CPUExecutionProvider"]
    )
    lstm_sess = ort.InferenceSession(
        str(lstm_onnx_path), providers=["CPUExecutionProvider"]
    )

    predictive_dir = MODELS_DIR / "predictive_models"
    thresholds = joblib.load(str(predictive_dir / "mpox_thresholds.pkl"))
    country_windows = joblib.load(str(predictive_dir / "country_windows.pkl"))

    return {
        "image_model": image_sess,
        "lstm_model": lstm_sess,
        "country_windows": country_windows,
        "low_threshold": thresholds["low_threshold"],
        "high_threshold": thresholds["high_threshold"],
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.artifacts = load_artifacts()
    yield


app = FastAPI(
    title="Integrated Mpox System API",
    description="Disease Detection (EfficientNet ONNX) & Outbreak Risk Prediction (LSTM ONNX)",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

_extra_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        *_extra_origins,
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper / prediction functions
# ---------------------------------------------------------------------------
def preprocess_pil_image(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((224, 224))
    img_array = np.asarray(img, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array.astype(np.float32, copy=False)


def validate_upload_extension(filename: str | None) -> None:
    if not filename:
        return
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise ValueError("Unsupported file extension")


def open_and_validate_image_bytes(img_bytes: bytes) -> Image.Image:
    if not img_bytes:
        raise ValueError("Empty upload")
    if len(img_bytes) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds 5 MB limit")

    try:
        img = Image.open(io.BytesIO(img_bytes))
        img = ImageOps.exif_transpose(img)
    except UnidentifiedImageError as exc:
        raise ValueError("Not an image") from exc

    return img


def predict_disease(img: Image.Image, *, threshold: float, image_model) -> dict:
    img_array = preprocess_pil_image(img)
    input_name = image_model.get_inputs()[0].name
    predictions = image_model.run(None, {input_name: img_array})[0]

    predicted_index = int(np.argmax(predictions))
    confidence = float(np.max(predictions))

    if confidence < threshold:
        return {"valid": False, "message": "Invalid or non-skin lesion image detected."}

    predicted_class = CLASS_NAMES[predicted_index]
    return {"valid": True, "disease": predicted_class, "confidence": confidence}


def classify_risk(
    predicted_value: float, *, low_threshold: float, high_threshold: float
) -> str:
    if predicted_value < low_threshold:
        return "Low"
    if predicted_value < high_threshold:
        return "Medium"
    return "High"


def predict_outbreak(
    country_name: str,
    *,
    lstm_model,
    country_windows,
    low_threshold: float,
    high_threshold: float,
) -> dict:
    if country_name not in country_windows:
        return {"error": "Country data not available."}

    recent_data = country_windows[country_name]
    recent_data = np.expand_dims(recent_data, axis=0).astype(np.float32, copy=False)
    input_name = lstm_model.get_inputs()[0].name
    predicted_value = float(lstm_model.run(None, {input_name: recent_data})[0][0][0])
    risk_level = classify_risk(
        predicted_value, low_threshold=low_threshold, high_threshold=high_threshold
    )
    return {"Predicted Rolling Avg (Scaled)": predicted_value, "Risk Level": risk_level}


def full_system_prediction(
    img: Image.Image,
    country_name: str,
    *,
    confidence_threshold: float,
    image_model,
    lstm_model,
    country_windows,
    low_threshold: float,
    high_threshold: float,
) -> dict:
    disease_result = predict_disease(
        img, threshold=confidence_threshold, image_model=image_model
    )

    if not disease_result["valid"]:
        return {"error": "Invalid or non-skin lesion image detected please try again."}

    predicted_disease = disease_result["disease"]
    confidence = f"{(float(disease_result['confidence']) * 100):.2f}%"

    if country_name not in country_windows:
        return {
            "Disease Prediction": predicted_disease,
            "Confidence": confidence,
            "Country": country_name,
            "Message": "Country data not available for outbreak prediction.",
        }

    if predicted_disease != "Monkeypox":
        return {
            "Disease Prediction": predicted_disease,
            "Confidence": confidence,
            "Country": country_name,
        }

    outbreak_result = predict_outbreak(
        country_name,
        lstm_model=lstm_model,
        country_windows=country_windows,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
    )

    return {
        "Disease Prediction": predicted_disease,
        "Confidence": confidence,
        "Country": country_name,
        "Regional Risk Level": outbreak_result["Risk Level"],
    }


# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------
class OutbreakRequest(BaseModel):
    country: str


# ---------------------------------------------------------------------------
# FastAPI routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health(request: Request):
    artifacts = getattr(request.app.state, "artifacts", None)
    return {"status": "ok", "models_loaded": artifacts is not None}


@app.get("/countries")
def get_countries():
    return {"countries": COUNTRIES}


@app.post("/predict")
async def predict(
    request: Request,
    image: UploadFile = File(...),
    country: str = Form(""),
):
    img_bytes = await image.read()
    try:
        validate_upload_extension(image.filename)
        img = open_and_validate_image_bytes(img_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded file as an image. Please try a valid image.",
        ) from exc

    normalized_country = normalize_country_name(country) or COUNTRIES[0]
    artifacts = request.app.state.artifacts

    result = full_system_prediction(
        img,
        normalized_country,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        image_model=artifacts["image_model"],
        lstm_model=artifacts["lstm_model"],
        country_windows=artifacts["country_windows"],
        low_threshold=artifacts["low_threshold"],
        high_threshold=artifacts["high_threshold"],
    )

    img_b64 = base64.b64encode(img_bytes).decode("utf-8")
    return {
        "result": result,
        "country": normalized_country,
        "img_b64": img_b64,
    }


@app.post("/predict/disease")
async def predict_disease_endpoint(
    request: Request,
    image: UploadFile = File(...),
):
    img_bytes = await image.read()
    try:
        validate_upload_extension(image.filename)
        img = open_and_validate_image_bytes(img_bytes)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded file as an image. Please try a valid image.",
        ) from exc

    artifacts = request.app.state.artifacts
    return predict_disease(
        img,
        threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        image_model=artifacts["image_model"],
    )


@app.post("/predict/outbreak")
def predict_outbreak_endpoint(request: Request, payload: OutbreakRequest):
    normalized_country = normalize_country_name(payload.country)
    artifacts = request.app.state.artifacts

    result = predict_outbreak(
        normalized_country,
        lstm_model=artifacts["lstm_model"],
        country_windows=artifacts["country_windows"],
        low_threshold=artifacts["low_threshold"],
        high_threshold=artifacts["high_threshold"],
    )
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    return {
        "country": normalized_country,
        "predicted_rolling_avg_scaled": result["Predicted Rolling Avg (Scaled)"],
        "risk_level": result["Risk Level"],
    }
