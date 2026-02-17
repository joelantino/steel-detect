import json
import os

def read_metrics():
    path = "metrics_report.txt"
    if not os.path.exists(path):
        print("Report not found.")
        return
        
    with open(path, "rb") as f:
        bytes_content = f.read()
    
    # Handle UTF-16 from PowerShell
    if bytes_content.startswith(b'\xff\xfe') or bytes_content.startswith(b'\xfe\xff'):
        content = bytes_content.decode('utf-16', errors='ignore')
    else:
        content = bytes_content.decode('utf-8', errors='ignore')
        
    print("FULL METRICS CONTENT:")
    print(content)

if __name__ == "__main__":
    read_metrics()
