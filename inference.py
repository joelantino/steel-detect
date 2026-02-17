"""
Steel Defect Detection — Robust Dual-Model Inference Engine

Architecture:
  YOLO  → Precision Expert (trained on NEU-DET 6 classes)
  DINO  → Recall Safety Net (zero-shot, any defect via text prompt)
  Smart Merge → Decision Engine (IoU + center distance dedup)
  Fallback Logic → Defect Guarantee Layer (re-run DINO if 0 detections)

Robustness Features:
  1. Multi-prompt DINO detection (recall boost)
  2. Dynamic confidence thresholds (per-model)
  3. Smart merge with IoU + center distance
  4. Unknown defect labeling (DINO-only detections)
  5. Fallback detection strategy (lower threshold re-scan)
  6. Small area noise filtering
"""

import torch
import numpy as np
import math
from PIL import Image
import logging
import os
import json
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from config import (
    DEVICE,
    YOLO_CONF_THRESHOLD,
    DINO_BOX_THRESHOLD,
    DINO_TEXT_THRESHOLD,
    DINO_FALLBACK_BOX_THRESHOLD,
    DINO_FALLBACK_TEXT_THRESHOLD,
    PROMPT_TEXT,
    DINO_PROMPTS,
    MINOR_DEFECT_THRESHOLD,
    CRITICAL_DEFECT_THRESHOLD,
    NEU_DET_CLASS_MAP,
    MODEL_ID,
    YOLO_MODEL_PATH,
    MERGE_IOU_THRESHOLD,
    MERGE_CENTER_DISTANCE,
    MIN_DETECTION_AREA,
    UNKNOWN_DEFECT_THRESHOLD,
    LORA_ADAPTER_PATH,  # Added
)

logger = logging.getLogger(__name__)


class DefectDetector:
    """
    Hybrid Defect Detector with 5 robustness layers.
    
    Layer 1: YOLO precision expert
    Layer 2: DINO recall safety net (multi-prompt)
    Layer 3: Smart merge (IoU + center distance)
    Layer 4: Unknown defect tagging
    Layer 5: Fallback detection (re-scan at lower threshold)
    """

    def __init__(self):
        self._dino_model = None
        self._dino_processor = None
        self._yolo_model = None
        self._dino_is_lora = False
        self._load_models()

    def _load_models(self):
        """Load both Grounding DINO (potentially with LoRA) and YOLO models."""
        
        # 1. Load Grounding DINO (with LoRA if available)
        self._load_dino()

        # 2. Load fine-tuned YOLO (if weights exist)
        if os.path.exists(YOLO_MODEL_PATH):
            try:
                from ultralytics import YOLO
                logger.info(f"Loading fine-tuned YOLO from {YOLO_MODEL_PATH}...")
                self._yolo_model = YOLO(YOLO_MODEL_PATH)
                logger.info("✅ YOLO loaded successfully.")
            except Exception as e:
                logger.error(f"❌ Failed to load YOLO: {e}")
                self._yolo_model = None
        else:
            logger.info(f"⚠️ YOLO weights not found at {YOLO_MODEL_PATH}. Running Grounding DINO only.")

    def _load_dino(self):
        """Load Grounding DINO and try to apply LoRA adapters."""
        logger.info(f"Loading Grounding DINO ({MODEL_ID})...")
        try:
            self._dino_processor = AutoProcessor.from_pretrained(MODEL_ID)
            self._dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_ID).to(DEVICE)
            
            # Check for LoRA
            if os.path.exists(LORA_ADAPTER_PATH):
                logger.info(f"Applying LoRA adapter from {LORA_ADAPTER_PATH}...")
                try:
                    from train_dino_lora import setup_lora, load_lora_weights
                    self._dino_model = setup_lora(self._dino_model)
                    self._dino_model = load_lora_weights(self._dino_model, LORA_ADAPTER_PATH)
                    self._dino_is_lora = True
                    logger.info("✅ LoRA adapter applied successfully.")
                except ImportError:
                    logger.warning("⚠️ train_dino_lora.py not found or incompatible. Implementing manual LoRA load...")
                    self._manual_lora_load()
                except Exception as e:
                    logger.error(f"❌ Failed to apply LoRA: {e}")

            if DEVICE == "cuda":
                self._dino_model = self._dino_model.half()
            
            self._dino_model.eval()
            
            dino_type = "LoRA" if self._dino_is_lora else "base"
            logger.info(f"✅ Grounding DINO ({dino_type}) loaded successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to load Grounding DINO: {e}")
            self._dino_model = None

    def _manual_lora_load(self):
        """Fallback for loading LoRA weights if the training script isn't available."""
        # This is a simplified version of the logic in train_dino_lora.py
        import torch.nn as nn
        import math
        
        try:
            # We need to inject the LoRALinear layers before loading weights
            # Replicating the minimal injection logic here
            class LoRALinear(nn.Module):
                def __init__(self, original_layer, rank, alpha, dropout=0.05):
                    super().__init__()
                    self.original = original_layer
                    self.scaling = alpha / rank
                    self.lora_A = nn.Linear(original_layer.in_features, rank, bias=False)
                    self.lora_B = nn.Linear(rank, original_layer.out_features, bias=False)
                    self.lora_dropout = nn.Dropout(dropout)
                    for p in self.original.parameters(): p.requires_grad = False
                def forward(self, x):
                    return self.original(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling

            # Load config to get rank/alpha
            config_path = os.path.join(LORA_ADAPTER_PATH, "lora_config.json")
            if not os.path.exists(config_path): return
            with open(config_path, "r") as f:
                lcfg = json.load(f)
            
            rank, alpha = lcfg.get("rank", 32), lcfg.get("alpha", 64)
            
            target_kw = {"query", "key", "value", "q_proj", "k_proj", "v_proj", "out_proj"}
            for name, module in list(self._dino_model.named_modules()):
                if isinstance(module, nn.Linear) and name.split(".")[-1] in target_kw:
                    if module.in_features >= 64 and module.out_features >= 64:
                        parts = name.split(".")
                        parent = self._dino_model
                        for p in parts[:-1]: parent = getattr(parent, p)
                        setattr(parent, parts[-1], LoRALinear(module, rank, alpha))
            
            # Load weights
            weights_path = os.path.join(LORA_ADAPTER_PATH, "lora_weights.pt")
            lora_state = torch.load(weights_path, map_location=DEVICE, weights_only=True)
            self._dino_model.load_state_dict(lora_state, strict=False)
            self._dino_is_lora = True
        except Exception as e:
            logger.error(f"Manual LoRA load failed: {e}")

    # ================================================================
    # LAYER 1: YOLO — Precision Expert
    # ================================================================
    def _predict_yolo(self, image: Image.Image):
        """Run fine-tuned YOLO detection with dynamic threshold."""
        if self._yolo_model is None:
            return []

        results = self._yolo_model(image, conf=YOLO_CONF_THRESHOLD)[0]
        detections = []
        for box in results.boxes:
            raw_label = str(int(box.cls))
            label = NEU_DET_CLASS_MAP.get(raw_label, results.names.get(int(box.cls), raw_label))
            bbox = [round(x, 2) for x in box.xyxy[0].tolist()]

            # Filter: Skip tiny noise detections
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < MIN_DETECTION_AREA:
                continue

            detections.append({
                "label": label,
                "confidence": round(float(box.conf), 3),
                "bbox": bbox,
                "source": "YOLOv8 (Fine-tuned)"
            })
        return detections

    # ================================================================
    # LAYER 2: DINO — Recall Safety Net (Multi-Prompt)
    # ================================================================
    def _predict_dino_single(self, image: Image.Image, prompt: str,
                              box_threshold: float, text_threshold: float):
        """Run Grounding DINO with a single prompt."""
        if self._dino_model is None:
            return []

        inputs = self._dino_processor(images=image, text=prompt, return_tensors="pt").to(DEVICE)
        if DEVICE == "cuda":
            inputs = {k: v.half() if v.dtype == torch.float32 else v for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._dino_model(**inputs)

        results = self._dino_processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=[image.size[::-1]]
        )[0]

        detections = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            bbox = [round(i, 2) for i in box.tolist()]

            # Filter: Skip tiny noise detections
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            if area < MIN_DETECTION_AREA:
                continue

            dino_source = "Grounding DINO (LoRA)" if self._dino_is_lora else "Grounding DINO"
            detections.append({
                "label": label,
                "confidence": round(score.item(), 3),
                "bbox": bbox,
                "source": dino_source
            })
        return detections

    def _predict_dino(self, image: Image.Image, deep_scan=True):
        """
        Multi-prompt DINO detection for maximum recall.
        - Primary: Combined prompt for speed.
        - Secondary (optional): Individual prompts for deep auditing.
        """
        # 1. Primary: Broad combined prompt
        all_dets = self._predict_dino_single(
            image, PROMPT_TEXT, DINO_BOX_THRESHOLD, DINO_TEXT_THRESHOLD
        )

        if not deep_scan:
            return all_dets

        # 2. Deep Audit: Individual prompts for tricky defects
        for prompt in DINO_PROMPTS:
            extra_dets = self._predict_dino_single(
                image, prompt, DINO_BOX_THRESHOLD, DINO_TEXT_THRESHOLD
            )
            # Only add if not already detected in same location
            for det in extra_dets:
                is_dup = False
                for existing in all_dets:
                    if self._is_duplicate(det, existing):
                        is_dup = True
                        break
                if not is_dup:
                    all_dets.append(det)

        return all_dets

    # ================================================================
    # LAYER 3: Smart Merge — IoU + Center Distance
    # ================================================================
    def _merge_detections(self, dino_dets, yolo_dets):
        """
        ACCURACY-FIRST MERGE:
        1. Prioritize YOLO detections (Precision Experts).
        2. Boost confidence for detections found by BOTH models (Confirmation).
        3. Add DINO detections ONLY if they are unique (High Recall).
        """
        final_dets = []
        
        # Track which DINO detections were used for confirmation
        confirmed_dino_indices = set()

        # 1. Start with YOLO as the ground truth precision expert
        for y_idx, y_det in enumerate(yolo_dets):
            # Check if any DINO detection confirms this YOLO detection
            for d_idx, d_det in enumerate(dino_dets):
                iou = self._compute_iou(y_det["bbox"], d_det["bbox"])
                dist = self._center_distance(y_det["bbox"], d_det["bbox"])
                
                if iou > 0.3 or dist < 40: # Broad overlap check
                    # CONFIRMATION BOOST: Increase confidence if both found it
                    y_det["confidence"] = min(0.99, y_det["confidence"] + 0.15)
                    y_det["source"] += " + DINO Confirmed"
                    confirmed_dino_indices.add(d_idx)
                    break
            
            final_dets.append(y_det)
        
        # 2. Add DINO items only if they fill a gap (Recall)
        for d_idx, d_det in enumerate(dino_dets):
            if d_idx in confirmed_dino_indices:
                continue
                
            is_unique = True
            for y_det in yolo_dets:
                iou = self._compute_iou(d_det["bbox"], y_det["bbox"])
                center_dist = self._center_distance(d_det["bbox"], y_det["bbox"])
                
                # If it overlaps significantly, assume YOLO/Already-processed got it right
                if iou > MERGE_IOU_THRESHOLD or center_dist < MERGE_CENTER_DISTANCE:
                    is_unique = False
                    break
            
            if is_unique:
                final_dets.append(d_det)

        return final_dets

    def _is_duplicate(self, det1, det2):
        """Check if two detections are duplicates using IoU + center distance."""
        iou = self._compute_iou(det1["bbox"], det2["bbox"])
        if iou > 0.6: # Stricter for intra-pipeline dedup
            return True

        center_dist = self._center_distance(det1["bbox"], det2["bbox"])
        if center_dist < (MERGE_CENTER_DISTANCE * 0.8):
            return True

        return False

    @staticmethod
    def _compute_iou(box1, box2):
        """Compute Intersection over Union between two [x1,y1,x2,y2] boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - inter

        return inter / union if union > 0 else 0

    @staticmethod
    def _center_distance(box1, box2):
        """Compute Euclidean distance between box centers."""
        cx1 = (box1[0] + box1[2]) / 2
        cy1 = (box1[1] + box1[3]) / 2
        cx2 = (box2[0] + box2[2]) / 2
        cy2 = (box2[1] + box2[3]) / 2
        return math.sqrt((cx1 - cx2) ** 2 + (cy1 - cy2) ** 2)

    @staticmethod
    def _compute_inclusion(box1, box2):
        """
        Compute what percentage of the smaller box is contained within the larger box.
        Useful for detecting when one model finds a 'sub-part' of a defect.
        """
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        smaller_area = min(area1, area2)
        if smaller_area <= 0: return 0
        return inter / smaller_area

    # ================================================================
    # LAYER 4: Unknown Defect Tagging & Filtering
    # ================================================================
    def _tag_unknown_defects(self, merged_dets):
        """
        1. Tag DINO-only detections as 'unknown_defect' if they don't match NEU-DET classes.
        2. FILTER: Unknown defects must have HIGHER confidence (>= 0.35) to be kept.
           This significantly increases precision by removing low-confidence hallucinations.
        """
        # Mapping synonyms to known classes to avoid marking valid DINO detections as 'unknown'
        synonym_map = {
            "crack": "crazing", "fracture": "crazing", "fissure": "crazing", "line": "crazing",
            "spot": "inclusion", "impurity": "inclusion", "inclusion": "inclusion",
            "rust": "patches", "corrosion": "patches", "oxidation": "patches", "patch": "patches",
            "pit": "pitted_surface", "hole": "pitted_surface", "cavity": "pitted_surface", "indent": "pitted_surface",
            "flake": "rolled_in_scale", "scale": "rolled_in_scale", "peel": "rolled_in_scale",
            "scratch": "scratches", "mark": "scratches", "streak": "scratches"
        }

        # Normalize: lower case, remove spaces, remove hyphens, remove parens
        def normalize(s):
            return s.lower().replace(" ", "").replace("-", "").replace("(", "").replace(")", "").strip()

        known_classes_norm = set(normalize(v.split("(")[0]) for v in NEU_DET_CLASS_MAP.values())
        
        filtered_dets = []

        for det in merged_dets:
            if "DINO" in det["source"]:
                label_raw = det["label"].lower()
                label_norm = normalize(label_raw)
                
                # Check directly in known classes OR through synonym map
                is_known = any(kc in label_norm or label_norm in kc for kc in known_classes_norm)
                if not is_known:
                    for syn, target in synonym_map.items():
                        if syn in label_norm:
                            is_known = True
                            # Optionally remap the label to the canonical name for better UI display
                            det["label"] = NEU_DET_CLASS_MAP.get([k for k,v in NEU_DET_CLASS_MAP.items() if v.startswith(target)][0], det["label"])
                            break
                
                if not is_known:
                    # STRICTER THRESHOLD FOR UNKNOWN DEFECTS
                    if det["confidence"] < UNKNOWN_DEFECT_THRESHOLD:
                        continue # Skip low-confidence unknown defects
                    
                    det["label"] = f"⚠️ unknown_defect ({det['label']})"
                    det["is_unknown"] = True
                else:
                    det["is_unknown"] = False
            else:
                det["is_unknown"] = False
            
            filtered_dets.append(det)

        return filtered_dets

    # ================================================================
    # LAYER 5: Fallback Detection Strategy
    # ================================================================
    def _fallback_detection(self, image: Image.Image):
        """
        If ZERO detections found by primary pipeline, re-run DINO
        at a LOWER threshold to guarantee defect coverage.
        Used in industrial inspection systems.
        """
        logger.info("⚠️ Zero detections — running FALLBACK detection at lower threshold...")

        fallback_dets = self._predict_dino_single(
            image,
            PROMPT_TEXT,
            DINO_FALLBACK_BOX_THRESHOLD,
            DINO_FALLBACK_TEXT_THRESHOLD,
        )

        # Tag fallback detections
        for det in fallback_dets:
            det["source"] = "Grounding DINO (Fallback)"
            det["is_fallback"] = True

        return fallback_dets

    # ================================================================
    # MAIN PREDICT — Tightly Integrated (Ensemble Audit)
    # ================================================================
    def predict(self, image: Image.Image, fast_sweep=True):
        """
        COLLABORATIVE ENSEMBLE PIPELINE (YOLO + DINO Audit):
        - fast_sweep=True: Only runs primary prompts (Speed optimized)
        - fast_sweep=False: Runs full 8-prompt audit (Accuracy optimized)
        """
        logger.info(f"--- Inference Start (Fast Sweep: {fast_sweep}) ---")
        
        # Step 1: YOLO Precision Sweep
        yolo_dets = self._predict_yolo(image)

        # Step 2: DINO Sweep
        dino_dets = self._predict_dino(image, deep_scan=not fast_sweep)

        # Step 3: Tight Integration (Merge & Verify)
        merged = self._collaborative_merge(dino_dets, yolo_dets)

        # Step 4: Unknown Defect Tagging
        merged = self._tag_unknown_defects(merged)

        # Step 5: Industrial Fallback
        used_fallback = False
        if len(merged) == 0:
            fallback_dets = self._fallback_detection(image)
            if fallback_dets:
                merged = self._tag_unknown_defects(fallback_dets)
                used_fallback = True

        status = self._classify_severity(len(merged))
        
        # Track counts for analytics
        models_used = set()
        for d in merged:
            if "YOLO" in d["source"]: models_used.add("YOLO (Precision)")
            if "DINO" in d["source"]: models_used.add("DINO (LoRA)")
            if "Fallback" in d["source"]: models_used.add("Fallback")

        return {
            "status": status,
            "defect_count": len(merged),
            "detections": merged,
            "model_used": " + ".join(sorted(models_used)) if models_used else "Collaborative Engine",
            "dino_count": len(dino_dets),
            "yolo_count": len(yolo_dets),
            "used_fallback": used_fallback,
        }

    def _collaborative_merge(self, dino_dets, yolo_dets):
        """
        Fuses detections using an Audit-Verify strategy.
        - High IoU (Overlap): If both agree, boost the box to 'High Confidence'.
        - High Inclusion: If one is a sub-part of the other, merge them.
        """
        final_dets = []
        dino_used = set()

        for y_det in yolo_dets:
            for d_idx, d_det in enumerate(dino_dets):
                if d_idx in dino_used: continue
                
                iou = self._compute_iou(y_det["bbox"], d_det["bbox"])
                inclusion = self._compute_inclusion(y_det["bbox"], d_det["bbox"])
                dist = self._center_distance(y_det["bbox"], d_det["bbox"])
                
                # COLLABORATIVE FILTER: If they overlap significantly OR one is inside the other
                if iou > 0.4 or inclusion > 0.8 or dist < 35:
                    # Consensus reached: Boost confidence and keep the larger (YOLO usually) box
                    y_det["confidence"] = min(0.99, y_det["confidence"] + 0.20)
                    y_det["source"] = "YOLO (Verified by DINO LoRA)"
                    dino_used.add(d_idx)
                    # We don't 'break' here to catch multiple DINO sub-parts for one YOLO box
            
            final_dets.append(y_det)

        # Add unique DINO detections (The 'Recall Safety Net')
        for d_idx, d_det in enumerate(dino_dets):
            if d_idx in dino_used: continue
            
            # Final check against currently kept detections to prevent sub-part duplicates
            is_unique = True
            for f_det in final_dets:
                iou = self._compute_iou(d_det["bbox"], f_det["bbox"])
                inclusion = self._compute_inclusion(d_det["bbox"], f_det["bbox"])
                
                if iou > 0.5 or inclusion > 0.7:
                    is_unique = False
                    break
            
            if is_unique:
                d_det["source"] = "DINO Audit (Recall Booster)"
                final_dets.append(d_det)

        return final_dets

    def _classify_severity(self, count):
        if count == 0:
            return "NO DEFECT"
        elif count <= CRITICAL_DEFECT_THRESHOLD - 1:
            return "MINOR DEFECT"
        else:
            return "CRITICAL DEFECT"

    def batch_predict(self, images: list):
        """Batch inference."""
        return [self.predict(img) for img in images]
