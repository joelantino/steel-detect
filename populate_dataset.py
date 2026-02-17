import numpy as np
from PIL import Image, ImageDraw
import os
import random

def create_synthetic_defect(output_path, defect_type="crack"):
    width, height = 640, 480
    base_color = 180
    noise = np.random.randint(-20, 20, (height, width), dtype=np.int16)
    data = (np.full((height, width), base_color, dtype=np.int16) + noise).clip(0, 255).astype(np.uint8)
    
    img = Image.fromarray(data).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    if defect_type == "crack":
        # Draw a "crack" (jagged dark line)
        start_x = random.randint(50, 400)
        start_y = random.randint(50, 300)
        points = [(start_x, start_y)]
        for i in range(4):
            points.append((points[-1][0] + random.randint(20, 100), points[-1][1] + random.randint(-50, 50)))
        draw.line(points, fill=(50, 50, 50), width=random.randint(2, 5))
        
    elif defect_type == "rust":
        # Draw a "rust" spot (reddish-brown patch)
        x = random.randint(100, 500)
        y = random.randint(100, 350)
        r = random.randint(20, 60)
        draw.ellipse([x-r, y-r, x+r, y+r], fill=(139, 69, 19), outline=(100, 50, 0))
        
    elif defect_type == "scratch":
        # Draw a "scratch" (thin bright line)
        x1, y1 = random.randint(0, 500), random.randint(0, 400)
        x2, y2 = x1 + random.randint(100, 300), y1 + random.randint(-50, 50)
        draw.line([(x1, y1), (x2, y2)], fill=(220, 220, 220), width=1)

    elif defect_type == "none":
        # No big defect, just noise
        pass
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Generated {defect_type} image: {output_path}")

def main():
    dataset_dir = "dataset"
    os.makedirs(dataset_dir, exist_ok=True)
    
    defects = ["crack", "rust", "scratch", "none", "crack", "rust"]
    for i, defect in enumerate(defects):
        path = os.path.join(dataset_dir, f"sample_{i}_{defect}.jpg")
        create_synthetic_defect(path, defect)

if __name__ == "__main__":
    main()
