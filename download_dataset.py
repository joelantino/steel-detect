from roboflow import Roboflow
import os

API_KEY = "dUoBjR34YAFAuEDVjGta"
WORKSPACE = "neudet-kroft"
PROJECT = "neu-det-0gjxj"
VERSION = 1

print(f"Connecting to {WORKSPACE}/{PROJECT}/{VERSION}...")
rf = Roboflow(api_key=API_KEY)

try:
    project = rf.workspace(WORKSPACE).project(PROJECT)
    dataset = project.version(VERSION).download("yolov8")
    print(f"Dataset downloaded to: {dataset.location}")
    
    # Organize dataset
    # Roboflow creates a folder named after the project/version
    # Standard location is usually in the current directory
except Exception as e:
    print(f"Error: {e}")
