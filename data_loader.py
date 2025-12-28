import requests
import json
import os

DATASET_URL = "https://datasets-server.huggingface.co/rows?dataset=ZodiacViews%2Fhoroscopes-1year6sept25&config=default&split=train&offset={offset}&length={length}"
OUTPUT_FILE = "raw_horoscopes.json"

def fetch_data():
    all_rows = []
    offset = 0
    length = 100
    
    print("Starting data download...")
    
    while True:
        url = DATASET_URL.format(offset=offset, length=length)
        print(f"Fetching offset {offset}...")
        try:
            response = requests.get(url)
            if response.status_code != 200:
                print(f"Failed to fetch data: {response.status_code}")
                break
                
            data = response.json()
            rows = data.get("rows", [])
            
            if not rows:
                break
                
            for row_item in rows:
                # Extract the actual content we need
                # The structure is list of objects with 'row' key
                if 'row' in row_item:
                    all_rows.append(row_item['row'])
            
            offset += length
            
            # Safety break for demo purposes or if dataset is huge (remove limit for full dataset)
            if offset >= 4000: 
                break
                
        except Exception as e:
            print(f"Error: {e}")
            break
            
    print(f"Downloaded {len(all_rows)} rows.")
    
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(all_rows, f, indent=2)
    print(f"Saved to {OUTPUT_FILE}")

if __name__ == "__main__":
    fetch_data()
