import cv2
import numpy as np

def draw_detections(frame, detections, status):
    """
    Draws bounding boxes and labels on an OpenCV frame.
    Also overlays the overall system status.
    """
    h, w, _ = frame.shape
    
    # Status Overlay Colors
    color_map = {
        "NO DEFECT": (0, 255, 0),    # Green
        "MINOR DEFECT": (0, 255, 255), # Yellow
        "CRITICAL DEFECT": (0, 0, 255) # Red
    }
    status_color = color_map.get(status, (255, 255, 255))

    # Draw Status Header
    cv2.rectangle(frame, (0, 0), (w, 50), (45, 45, 45), -1)
    cv2.putText(frame, f"SYSTEM STATUS: {status}", (20, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)

    # Draw Boxes
    for det in detections:
        bbox = det["bbox"]
        label = det["label"]
        conf = det["confidence"]
        
        x1, y1, x2, y2 = map(int, bbox)
        
        # Draw Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)
        
        # Label with background
        label_text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, y1 - th - 5), (x1 + tw, y1), status_color, -1)
        cv2.putText(frame, label_text, (x1, y1 - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    return frame

def add_fps(frame, fps):
    """Adds FPS counter to the frame."""
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame.shape[1] - 120, 35), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame
