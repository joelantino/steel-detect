from ultralytics import YOLO
import os
import json
from config import YOLO_MODEL_PATH

def evaluate_performance():
    """
    Evaluates the model using standard COCO metrics (mAP, Precision, Recall).
    """
    print("--- Model Performance Evaluation ---")
    
    # Path to the best weights
    weights = YOLO_MODEL_PATH
    if not os.path.exists(weights):
        # Fallback to the nano weights if high_acc is still training but has a 'best.pt'
        weights = "runs/detect/steel_defect_fine_tuned/weights/best.pt"
        
    if not os.path.exists(weights):
        print(f"Error: Weights not found at {weights}")
        return

    print(f"Loading weights from: {weights}")
    model = YOLO(weights)
    
    # Path to the data.yaml
    data_path = os.path.join(os.getcwd(), "NEU-DET-1", "data.yaml")
    
    print("Running validation on the TEST set...")
    # validation on the test split defined in data.yaml
    metrics = model.val(data=data_path, split='test')
    
    # Extract key metrics
    results = {
        "mAP50": round(metrics.box.map50, 4),
        "mAP50_95": round(metrics.box.map, 4),
        "Precision": round(metrics.box.mp, 4),
        "Recall": round(metrics.box.mr, 4),
        "Fitness": round(metrics.fitness, 4)
    }
    
    print("\nVAL_METRICS_SUMMARY:")
    print(json.dumps(results, indent=4))
    
    print("\nMetric Definitions:")
    print("- Precision: Accuracy of the positive predictions.")
    print("- Recall: Fraction of all actual defects correctly identified.")
    print("- mAP50: Mean Average Precision at IoU threshold 0.5 (Industry Standard).")
    print("- mAP50-95: Mean Average Precision averaged over multiple IoU thresholds (Overall Robustness).")

if __name__ == "__main__":
    evaluate_performance()
