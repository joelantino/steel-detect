import cv2
import time
import logging
from PIL import Image
from inference import DefectDetector
from utils import draw_detections, add_fps
from config import CAMERA_INDEX, FRAME_SKIP

logger = logging.getLogger(__name__)

class CameraStream:
    def __init__(self):
        self.detector = DefectDetector()
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            logger.error("Could not open camera stream.")
            raise RuntimeError("Camera not found.")

    def run(self):
        """Main loop for camera inference."""
        logger.info("Starting live camera feed. Press 'q' to exit.")
        frame_count = 0
        last_detections = []
        last_status = "NO DEFECT"
        
        prev_time = time.time()
        
        try:
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                # Performance optimization: Frame skipping
                if frame_count % FRAME_SKIP == 0:
                    # Convert to PIL for Grounding DINO
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result = self.detector.predict(pil_img)
                    last_detections = result["detections"]
                    last_status = result["status"]

                # Visualization
                frame = draw_detections(frame, last_detections, last_status)
                
                # FPS Calculation
                current_time = time.time()
                fps = 1 / (current_time - prev_time)
                prev_time = current_time
                frame = add_fps(frame, fps)

                cv2.imshow("Steel Defect Detection - Industrial AI", frame)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                frame_count += 1
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            logger.info("Camera stream closed.")
