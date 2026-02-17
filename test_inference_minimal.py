
import os
import sys
from PIL import Image
from inference import DefectDetector

def test_inference():
    print("Initializing DefectDetector...")
    detector = DefectDetector()
    
    img_path = "test_images/synthetic_defect.jpg"
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found.")
        return
    
    print(f"Running prediction on {img_path}...")
    image = Image.open(img_path).convert("RGB")
    result = detector.predict(image)
    
    import json
    print("Result:")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    test_inference()
