import torch
import logging
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from config import MODEL_ID, YOLO_MODEL_PATH, DEVICE

logger = logging.getLogger(__name__)

class ModelLoader:
    _instance = None
    _model = None
    _processor = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(ModelLoader, cls).__new__(cls)
        return cls._instance

    def load(self):
        """Lazy loads the appropriate model (YOLO if fine-tuned, otherwise Grounding DINO)."""
        import os
        from ultralytics import YOLO
        
        # Check if fine-tuned YOLO exists
        if os.path.exists(YOLO_MODEL_PATH):
            if self._model is None:
                logger.info(f"Loading fine-tuned YOLO model from {YOLO_MODEL_PATH}...")
                self._model = YOLO(YOLO_MODEL_PATH)
                self._model_type = "yolo"
            return self._model, None

        # Fallback to Grounding DINO
        if self._model is None:
            logger.info(f"Fine-tuned model not found. Loading Grounding DINO {MODEL_ID}...")
            try:
                self._processor = AutoProcessor.from_pretrained(MODEL_ID)
                self._model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
                if DEVICE == "cuda":
                    self._model = self._model.half()
                self._model.eval()
                self._model_type = "grounding_dino"
            except Exception as e:
                logger.error(f"Failed to load Grounding DINO: {e}")
                raise

        return self._model, self._processor

    @property
    def model(self):
        if self._model is None:
            self.load()
        return self._model

    @property
    def processor(self):
        if self._processor is None:
            self.load()
        return self._processor

    @property
    def model_type(self):
        if self._model is None:
            self.load()
        return getattr(self, "_model_type", None)
