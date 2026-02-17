from roboflow import Roboflow
import traceback

rf = Roboflow(api_key="dUoBjR34YAFAuEDVjGta")
try:
    print("Listing workspaces...")
    workspaces = rf.workspaces()
    print(f"Workspaces: {workspaces}")
    
    # Try to access the specific one mentioned
    print("Accessing 'neudatasetoriginal'...")
    workspace = rf.workspace("neudatasetoriginal")
    print(f"Workspace object: {workspace}")
    
    print("Listing projects...")
    projects = workspace.projects()
    print(f"Projects: {projects}")

except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
