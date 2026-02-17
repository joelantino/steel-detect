import requests
import json

API_KEY = "dUoBjR34YAFAuEDVjGta"
WORKSPACE = "neudet-kroft"
PROJECT = "neu-det-0gjxj"

url = f"https://api.roboflow.com/{WORKSPACE}/{PROJECT}?api_key={API_KEY}"

print(f"Requesting URL: {url.replace(API_KEY, 'HIDDEN')}")
try:
    response = requests.get(url)
    print(f"Status Code: {response.status_code}")
    with open("roboflow_response.json", "w") as f:
        json.dump(response.json(), f, indent=4)
    print("Response saved to roboflow_response.json")
except Exception as e:
    print(f"Error: {e}")
