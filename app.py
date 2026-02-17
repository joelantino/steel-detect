import argparse
import logging
import sys
from camera import CameraStream
from evaluator import Evaluator
from inference import DefectDetector
from PIL import Image
from utils import draw_detections
import cv2
import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="Steel Defect Detection System")
    parser.add_argument("--mode", type=str, choices=["camera", "image", "evaluate"], default="camera",
                        help="Mode to run the system in: camera, image, or evaluate.")
    parser.add_argument("--path", type=str, help="Path to image file (for image mode) or folder (for evaluate mode).")
    
    args = parser.parse_args()

    if args.mode == "camera":
        try:
            stream = CameraStream()
            stream.run()
        except Exception as e:
            logger.error(f"Camera session failed: {e}")
            sys.exit(1)

    elif args.mode == "image":
        if not args.path:
            logger.error("Error: --path is required for image mode.")
            sys.exit(1)
        
        detector = DefectDetector()
        image = Image.open(args.path).convert("RGB")
        result = detector.predict(image)
        
        logger.info(f"Detection Result: {result['status']} ({result['defect_count']} defects)")
        
        # Visualize and show
        frame = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        frame = draw_detections(frame, result["detections"], result["status"])
        cv2.imshow("Result", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    elif args.mode == "evaluate":
        evaluator = Evaluator()
        path = args.path if args.path else "dataset"
        evaluator.run_evaluation(path)

if __name__ == "__main__":
    main()
