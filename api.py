from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
import uvicorn
import io
import os
import json
import time
import threading
from PIL import Image
from inference import DefectDetector
from config import HOST, PORT

app = FastAPI(title="Steel Defect Detection API")

# Initialize detector lazily in a background thread to prevent blank UI while loading 1GB+ models
detector = None

def load_detector():
    global detector
    print("[System] Starting AI Engine initialization in background...")
    detector = DefectDetector()
    print("[System] AI Engine ready for inference.")

# Start loading immediately but don't block uvicorn
threading.Thread(target=load_detector, daemon=True).start()

from evaluation_manager import get_performance_metrics, get_validation_gallery

# ============================================================
# ENDPOINTS
# ============================================================

@app.get("/status")
async def get_status():
    """Returns the initialization status of the AI engine."""
    if detector is None:
        return {"ready": False, "message": "AI Engine is booting up (Materializing LoRA + DINO)..."}
    return {"ready": True, "message": "System Online"}

@app.get("/metrics")
async def fetch_metrics():
    """Returns model performance metrics."""
    return get_performance_metrics()


@app.get("/gallery")
async def fetch_gallery():
    """Returns validation gallery with 2 images per class."""
    if detector is None:
        return {"error": "AI Engine is still initializing. Please wait.", "ready": False}
    return get_validation_gallery(detector)


@app.get("/", response_class=HTMLResponse)
def read_root():
    template_path = os.path.join("templates", "index.html")
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


@app.post("/predict")
async def predict_defect(file: UploadFile = File(...)):
    """
    Endpoint for defect detection on uploaded images.
    Returns JSON with bounding boxes + classification.
    """
    if detector is None:
        return {"error": "AI Engine is still initializing. Please wait 1-2 minutes.", "ready": False}
    
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert("RGB")
    result = detector.predict(image)
    return result

if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT)
