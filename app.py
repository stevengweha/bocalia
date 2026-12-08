import io
import datetime
from pathlib import Path

import numpy as np
import cv2
import onnxruntime as ort
import uvicorn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI()
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
templates = Jinja2Templates(directory=BASE_DIR / "templates")

CLOUD_MODEL_PATH = BASE_DIR / "models" / "cloud_model.onnx"
DIGIT_MODEL_PATH = BASE_DIR / "models" / "digit_model.onnx"
CLOUD_CLASSES = [
    "cirriform clouds", "clear sky", "cumulonimbus clouds", "cumulus clouds",
    "high cumuliform clouds", "stratiform clouds", "stratocumulus clouds",
]

cloud_session = None
digit_session = None


def log(message: str, level: str = "INFO"):
    now = datetime.datetime.now().strftime("%H:%M:%S")
    colors = {"INFO": "\033[94m", "SUCCESS": "\033[92m",
              "WARNING": "\033[93m", "ERROR": "\033[91m"}
    print(f"{colors.get(level.upper(), '')}[{level}] {now} — {message}\033[0m")


@app.on_event("startup")
async def load_models():
    global cloud_session, digit_session
    try:
        cloud_session = ort.InferenceSession(
            str(CLOUD_MODEL_PATH), providers=["CPUExecutionProvider"]
        )
        log("Modèle nuages (ONNX) chargé.", "SUCCESS")
    except Exception as e:
        cloud_session = None
        log(f"Erreur modèle nuages : {e}", "ERROR")
    try:
        digit_session = ort.InferenceSession(
            str(DIGIT_MODEL_PATH), providers=["CPUExecutionProvider"]
        )
        log("Modèle chiffres (ONNX) chargé.", "SUCCESS")
    except Exception as e:
        digit_session = None
        log(f"Erreur modèle chiffres : {e}", "ERROR")


@app.get("/")
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="home.html")


@app.get("/nuages")
async def page_nuages(request: Request):
    return templates.TemplateResponse(request=request, name="nuages.html")


@app.get("/chiffres")
async def page_chiffres(request: Request):
    return templates.TemplateResponse(request=request, name="chiffres.html")


@app.post("/predict/")
async def predict_cloud(file: UploadFile = File(...)):
    if cloud_session is None:
        return JSONResponse({"error": "Le modèle nuages n’est pas chargé."}, status_code=500)
    try:
        image = Image.open(io.BytesIO(await file.read())).convert("RGB")
        width, height = image.size
        if width <= height:
            resized = (256, int(256 * height / width))
        else:
            resized = (int(256 * width / height), 256)
        image = image.resize(resized, Image.Resampling.BILINEAR)
        left = round((image.width - 224) / 2)
        top = round((image.height - 224) / 2)
        image = image.crop((left, top, left + 224, top + 224))

        x = np.asarray(image, dtype=np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        x = np.transpose(x, (2, 0, 1))[None, ...]
        input_name = cloud_session.get_inputs()[0].name
        logits = cloud_session.run(None, {input_name: x})[0][0]
        scores = np.exp(logits - np.max(logits))
        probs = scores / scores.sum()
        top_indices = np.argsort(probs)[-3:][::-1]
        items = [
            {"label": CLOUD_CLASSES[i], "confidence": float(probs[i])}
            for i in top_indices
        ]
        log(f"Nuage : {items[0]['label']} ({items[0]['confidence']:.2f})", "SUCCESS")
        return {"prediction": items[0]["label"],
                "confidence": items[0]["confidence"],
                "top": items}
    except Exception as e:
        log(f"Erreur nuages : {e}", "ERROR")
        return JSONResponse({"error": f"Erreur lors de la prédiction : {e}"}, status_code=500)


def find_digit_masks(gray: np.ndarray) -> list[np.ndarray]:
    """
    Découpe le dessin en chiffres individuels.
    Chaque composante connexe (trait continu) est un candidat chiffre.
    Retourne les masques de chaque chiffre, triés de gauche à droite.
    """
    H, W = gray.shape
    _, thresh = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(thresh, connectivity=8)

    min_area = max(30, int(0.001 * H * W))
    min_height = int(0.05 * H)

    blobs = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < min_area or h < min_height:
            continue
        mask = (labels[y:y+h, x:x+w] == i).astype(np.uint8) * 255
        blobs.append((x, mask))

    blobs.sort(key=lambda b: b[0])
    return [mask for _, mask in blobs]


def digit_to_28x28(mask: np.ndarray) -> np.ndarray:
    """Recadre, redimensionne en 20x20 (ratio conservé) et centre dans 28x28 (format d'entrainement)."""
    x, y, w, h = cv2.boundingRect(mask)
    digit = mask[y:y+h, x:x+w]

    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
    digit = cv2.resize(digit, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((28, 28), dtype=np.uint8)
    x_off, y_off = (28 - new_w) // 2, (28 - new_h) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = digit
    return canvas


def preprocess_digits(gray: np.ndarray) -> np.ndarray:
    """Retourne un batch (N, 28, 28, 1) : un élément par chiffre détecté."""
    masks = find_digit_masks(gray)
    if not masks:
        raise ValueError("Dessinez d’abord un chiffre.")
    batch = np.stack([digit_to_28x28(m) for m in masks]).astype("float32") / 255.0
    return batch.reshape(-1, 28, 28, 1)


@app.post("/predict-digit/")
async def predict_digit(file: UploadFile = File(...)):
    if digit_session is None:
        return JSONResponse({"error": "Le modèle chiffres n’est pas chargé."}, status_code=500)
    try:
        raw = await file.read()
        gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError("Image illisible.")

        batch = preprocess_digits(gray)
        input_name = digit_session.get_inputs()[0].name
        probs = digit_session.run(None, {input_name: batch})[0]

        # Certains modèles retournent des logits plutôt que des probabilités.
        if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):
            e = np.exp(probs - probs.max(axis=1, keepdims=True))
            probs = e / e.sum(axis=1, keepdims=True)

        digits = []
        for i, p in enumerate(probs):
            best = int(np.argmax(p))
            digits.append({
                "position": i,
                "label": str(best),
                "confidence": float(p[best]),
            })

        number = "".join(d["label"] for d in digits)
        # La confiance du nombre correspond au chiffre le moins sûr.
        global_conf = min(d["confidence"] for d in digits)

        log(f"Nombre détecté : {number} ({len(digits)} chiffre(s), confiance {global_conf:.2f})", "SUCCESS")
        return {
            "prediction": number,
            "confidence": global_conf,
            "digits": digits,
            "top": [],
        }
    except ValueError as e:
        return JSONResponse({"error": str(e)}, status_code=400)
    except Exception as e:
        log(f"Erreur chiffres : {e}", "ERROR")
        return JSONResponse({"error": f"Erreur lors de la prédiction : {e}"}, status_code=500)


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8070, reload=True)