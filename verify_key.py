from roboflow import Roboflow
API_KEY = "dUoBjR34YAFAuEDVjGta"
try:
    rf = Roboflow(api_key=API_KEY)
    print("Authentication successful (Roboflow object created)")
    # Try reaching out to API
    print("Fetching workspace list...")
    # rf.workspaces() which was failing might be wrong, let's try a simple project fetch
    project = rf.project("neu-det") 
    print(f"Project found: {project.name}")
except Exception as e:
    print(f"Error: {e}")
