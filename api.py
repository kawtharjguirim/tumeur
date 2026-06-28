"""
TumorNet v10 — FastAPI (Windows Local)
Lancer : uvicorn api:app --reload --port 8000
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from PIL import Image
import io, os

app = FastAPI(title="TumorNet v10 API", version="10.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

MODELS_DIR  = r"C:\Users\ACER\Downloads\deepfinal\models"
MODEL_PATH  = os.path.join(MODELS_DIR, "tumor_model.h5")
AE_PATH     = os.path.join(MODELS_DIR, "autoencoder.h5")
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
STADE_MAP   = {"No Tumor": "Stade 0", "Glioma": "Stade II-IV",
               "Meningioma": "Stade I-II", "Pituitary": "Stade I-II"}
THRESHOLD   = 0.70

model, ae = None, None

@app.on_event("startup")
def load_models():
    global model, ae
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH, compile=False)
        print(f"✅ Modèle chargé : {MODEL_PATH}")
    else:
        print(f"❌ Modèle introuvable : {MODEL_PATH}")
    if os.path.exists(AE_PATH):
        ae = tf.keras.models.load_model(AE_PATH, compile=False)
        print(f"✅ Auto-encodeur chargé : {AE_PATH}")

@app.get("/health")
def health():
    return {
        "status":      "ok",
        "model":       "loaded" if model else "missing",
        "autoencoder": "loaded" if ae    else "missing",
        "classes":     CLASS_NAMES,
    }

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "Modèle non chargé")
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB").resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    inp = preprocess_input(np.expand_dims(arr, 0))

    probs = model.predict(inp, verbose=0)[0]
    idx   = int(np.argmax(probs))
    conf  = float(probs[idx])
    name  = CLASS_NAMES[idx]

    # Anomalie
    anomaly, mse = False, 0.0
    if ae:
        small = np.array(img.resize((128, 128)), dtype=np.float32) / 255.0
        recon = ae.predict(np.expand_dims(small, 0), verbose=0)
        mse   = float(np.mean((small - recon[0]) ** 2))
        anomaly = mse > 0.02

    return {
        "class":        name,
        "stade":        STADE_MAP[name],
        "confidence":   round(conf, 4),
        "uncertain":    conf < THRESHOLD,
        "anomaly":      anomaly,
        "anomaly_mse":  round(mse, 6),
        "probabilities": {n: round(float(p), 4)
                          for n, p in zip(CLASS_NAMES, probs)},
    }
