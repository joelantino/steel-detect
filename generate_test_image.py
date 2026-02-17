import numpy as np
from PIL import Image, ImageDraw
import os

def create_synthetic_defect(output_path="test_images/synthetic_defect.jpg"):
    # Create a neutral grey background (brushed steel look)
    width, height = 640, 480
    base_color = 180
    noise = np.random.randint(-20, 20, (height, width), dtype=np.int16)
    data = (np.full((height, width), base_color, dtype=np.int16) + noise).clip(0, 255).astype(np.uint8)
    
    img = Image.fromarray(data).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # Draw a "crack" (jagged dark line)
    crack_points = [(100, 100), (150, 120), (200, 110), (300, 150), (400, 140)]
    draw.line(crack_points, fill=(50, 50, 50), width=3)
    
    # Draw a "rust" spot (reddish-brown patch)
    draw.ellipse([300, 300, 350, 350], fill=(139, 69, 19), outline=(100, 50, 0))
    
    # Draw a "scratch" (thin bright line)
    draw.line([(50, 400), (500, 420)], fill=(220, 220, 220), width=1)
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    img.save(output_path)
    print(f"Synthetic defect image saved to {output_path}")

if __name__ == "__main__":
    create_synthetic_defect()
