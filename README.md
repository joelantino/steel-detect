# Steel Surface Defect Detection System

A production-ready Industrial AI system for real-time steel surface defect detection using **Grounding DINO** (Zero-Shot Object Detection).

## 🚀 Features
- **High Accuracy Fine-Tuning**: Support for YOLOv11 fine-tuned on the NEU-DET (Northeastern University) dataset.
- **Zero-Shot Detection**: Fallback to Grounding DINO for general defect labeling without training.
- **Roboflow Integration**: Automated dataset ingestion via Roboflow API.
- **Industrial Performance**: Optimized for CPU/GPU with modular inference logic.
- **REST API**: FastAPI wrapper for remote inference with model auto-switching.
- **Severity Logic**: Automatically classifies surfaces as NO DEFECT, MINOR, or CRITICAL.

## 📁 Structure
- `app.py`: Main entry point (CLI).
- `api.py`: FastAPI server.
- `camera.py`: Live video processing.
- `inference.py`: Core detection logic.
- `model_loader.py`: Singleton model manager.
- `evaluator.py`: Performance evaluation script.
- `config.py`: Global settings and thresholds.

## 🛠️ Installation

1. **Clone and Setup Environment**
   ```bash
   pip install -r requirements.txt
   ```

2. **Hardware Requirements**
   - NVIDIA GPU (Recommended) or CPU.
   - Webcam (for live mode).

## 🏃 Usage

### 1. Live Camera Detection
```bash
python app.py --mode camera
```

### 2. Static Image Inference
```bash
python app.py --mode image --path test_images/sample.jpg
```

### 3. Start API Server
```bash
python api.py
```
Test with curl:
```bash
curl -X POST -F "file=@test_images/sample.jpg" http://localhost:8000/predict
```

### 4. Run Evaluation
```bash
python app.py --mode evaluate
```

### 5. Fine-Tune Model (Optional)
```bash
python train_model.py
```
This will download the NEU-DET dataset from Roboflow and fine-tune a YOLO model on your CPU/GPU.
Build the container:
```bash
docker build -t steel-defect-detector .
```
Run the API:
```bash
docker run -p 8000:8000 steel-defect-detector
```

## ⚙️ Configuration
Adjust `config.py` to tune:
- `BOX_THRESHOLD`: Sensitivity of detections.
- `TEXT_THRESHOLD`: Text alignment confidence.
- `PROMPT_TEXT`: Specific defect labels to search for.
- `DEFECT_SEVERITY_THRESHOLD`: Detection count logic for status.

---

