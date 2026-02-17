import torch
import os

# Model Configuration
MODEL_ID = "IDEA-Research/grounding-dino-base"

# YOLO weights - use best available in priority order
_weight_candidates = [
    "runs/detect/steel_max_precision/weights/best.pt",
    "runs/detect/steel_defect_fine_tuned/weights/best.pt",
    "runs/detect/max_precision_model/weights/best.pt",
    "runs/detect/train/weights/best.pt",
]
YOLO_MODEL_PATH = next((w for w in _weight_candidates if os.path.exists(w)), _weight_candidates[0])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# INFERENCE THRESHOLDS (MAXIMUM RECALL STRATEGY)
# ============================================================
# Optimized to catch "each and every defect" including small pits
YOLO_CONF_THRESHOLD = 0.10     # Catch faint features
DINO_BOX_THRESHOLD = 0.10      # High sensitivity for zero-shot
DINO_TEXT_THRESHOLD = 0.10

# Fallback - Extreme scan
DINO_FALLBACK_BOX_THRESHOLD = 0.05
DINO_FALLBACK_TEXT_THRESHOLD = 0.05

# Legacy (used by old code paths)
BOX_THRESHOLD = DINO_BOX_THRESHOLD
TEXT_THRESHOLD = DINO_TEXT_THRESHOLD

# ============================================================
# MULTI-PROMPT STRATEGY (VISUAL DESCRIPTOR ORIENTED)
# ============================================================
# Use visual features rather than just names for better DINO alignment
DINO_PROMPTS = [
    "diagonal crack line fracture fissure",      
    "jagged metal crack breakage",
    "brown rust patch corrosion oxidation",    
    "rusty inclusion spot impurity",
    "tiny dark pit hole cavity",        
    "pitted surface texture indents", 
    "long straight line scratch mark",
    "rolled-in scale flake metal peel"          
]

PROMPT_TEXT = "cracks. rust patches. metal inclusion. tiny pits. surface holes. rolled-in scale. scratches."

# ============================================================
# SMART MERGE SETTINGS
# ============================================================
MERGE_IOU_THRESHOLD = 0.45       
MERGE_CENTER_DISTANCE = 25       # Closer together to allow dense pits
MIN_DETECTION_AREA = 10          # Catch even the smallest pits (tiny holes)

# ============================================================
# SEVERITY CLASSIFICATION
# ============================================================
MINOR_DEFECT_THRESHOLD = 1
CRITICAL_DEFECT_THRESHOLD = 3
UNKNOWN_DEFECT_THRESHOLD = 0.15

# Camera Configuration
CAMERA_INDEX = 0
FRAME_SKIP = 2

# Evaluation Configuration
DATASET_PATH = "NEU-DET-1/test/images"
RESULTS_FILE = "evaluation_results.csv"

# API Configuration
HOST = "0.0.0.0"
PORT = 8000

# ============================================================
# LoRA FINE-TUNING CONFIGURATION
# ============================================================
LORA_ADAPTER_PATH = "runs/dino_lora/best_adapter"
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05

# Dataset Class Mapping (Expanded for DINO prompt matching)
NEU_DET_CLASS_MAP = {
    '0': 'crazing (crack fracture)',
    '1': 'inclusion (metal spot)',
    '2': 'patches (rust corrosion)',
    '3': 'pitted_surface (pits holes)',
    '4': 'rolled_in_scale (flakes)',
    '5': 'scratches (lines)'
}
