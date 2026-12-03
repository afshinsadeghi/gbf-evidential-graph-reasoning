import json
import os

def read_json_datafile(json_path):
    """
    Reads a JSON file and returns its content.
    
    Parameters:
        json_path (str): The path to the JSON file.
        
    Returns:
        dict: The content of the JSON file.
    """
    print("Looking for file at:", json_path)
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Could not find file at {json_path}")

    with open(json_path, "r") as f:
        #content = f.read()
        #print(content[0:100])  # Print the first 100 characters of the file content
        data = json.load(f, strict=False)
    text = []
    for item in data:
        text.append(item["claim"])
    return text
