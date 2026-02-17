from inference import DefectDetector
from PIL import Image
import os
import logging

logging.basicConfig(level=logging.INFO)

def test():
    detector = DefectDetector()
    # Pick a random test image from Roboflow dataset
    test_img_dir = "NEU-DET-1/test/images"
    test_imgs = os.listdir(test_img_dir)
    if not test_imgs:
        print("No test images found.")
        return
        
    img_path = os.path.join(test_img_dir, test_imgs[0])
    print(f"Testing image: {img_path}")
    image = Image.open(img_path).convert("RGB")
    
    result = detector.predict(image)
    print("--- DETECTION RESULT ---")
    print(f"Status: {result['status']}")
    print(f"Defects: {result['defect_count']}")
    print(f"Model Used: {result['model_used']}")
    for d in result['detections']:
        print(f" - {d['label']}: {d['confidence']} at {d['bbox']}")

if __name__ == "__main__":
    test()
