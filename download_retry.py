from roboflow import Roboflow
import os

API_KEY = "dUoBjR34YAFAuEDVjGta"
try:
    rf = Roboflow(api_key=API_KEY)
    # Just try to get the project directly without workspace if possible
    project = rf.project("neu-det")
    print(f"Project name: {project.name}")
    dataset = project.version(1).download("yolov8")
    print(f"Downloaded to: {dataset.location}")
except Exception as e:
    print(f"Attempt 1 failed: {e}")
    try:
        # Try with workspace
        project = rf.workspace("neudatasetoriginal").project("neu-det")
        dataset = project.version(1).download("yolov8")
        print(f"Attempt 2 success: {dataset.location}")
    except Exception as e2:
        print(f"Attempt 2 failed: {e2}")
