import os
import json
import pandas as pd
import numpy as np
import logging
from PIL import Image
from tqdm import tqdm
from inference import DefectDetector
from config import DATASET_PATH, RESULTS_FILE
from sklearn.metrics import confusion_matrix, precision_score, recall_score

logger = logging.getLogger(__name__)

class Evaluator:
    def __init__(self):
        self.detector = DefectDetector()

    def run_evaluation(self, folder_path=DATASET_PATH):
        """
        Runs evaluation on a folder of images.
        Note: True labels are expected to be in a companion JSON or encoded in filename for this example.
        If no ground truth is available, it just generates a report of detections.
        """
        logger.info(f"Starting evaluation on {folder_path}...")
        
        results = []
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not image_files:
            logger.warning("No images found for evaluation.")
            return

        for img_file in tqdm(image_files):
            img_path = os.path.join(folder_path, img_file)
            image = Image.open(img_path).convert("RGB")
            
            prediction = self.detector.predict(image)
            
            results.append({
                "filename": img_file,
                "status": prediction["status"],
                "defect_count": prediction["defect_count"],
                "detections": json.dumps(prediction["detections"])
            })

        df = pd.DataFrame(results)
        df.to_csv(RESULTS_FILE, index=False)
        logger.info(f"Evaluation results saved to {RESULTS_FILE}")
        
        # Skeleton for metric calculation if user wants to compare with ground truth
        # self._compute_metrics(df)

    def _compute_metrics(self, df):
        """
        Placeholder for mAP and Confusion Matrix.
        Requires Ground Truth labels.
        """
        # In a real scenario, we'd load COCO JSON and compare labels.
        pass

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    evaluator = Evaluator()
    evaluator.run_evaluation()
