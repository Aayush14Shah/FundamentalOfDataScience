import json
import os

file_path = r'd:/Users/Admin/Documents/GitHub/FDS/FundamentalOfDataScience/BERT analysis.ipynb'

try:
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    decoder = json.JSONDecoder()
    obj, idx = decoder.raw_decode(content)
    
    print(f"Successfully decoded JSON up to index {idx}.")
    
    if idx < len(content):
        print(f"File has {len(content) - idx} extra characters. Truncating...")
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, indent=1)
        print("File fixed and saved.")
    else:
        print("File appears to be valid JSON already.")

except json.JSONDecodeError as e:
    print(f"Error decoding JSON: {e}")
except Exception as e:
    print(f"An error occurred: {e}")
