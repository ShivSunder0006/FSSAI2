import os
import requests
import urllib3
from pathlib import Path
from tqdm import tqdm

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

def download_file(url, target_path):
    print(f"Downloading {url} to {target_path}...")
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    }
    response = requests.get(url, stream=True, headers=headers, verify=False)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 # 1 Kibibyte
    
    with open(target_path, 'wb') as file, tqdm(
            desc=target_path.name,
            total=total_size,
            unit='iB',
            unit_scale=True,
            unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            file.write(data)
            bar.update(len(data))
    
    print(f"Successfully downloaded {target_path.name}")

if __name__ == "__main__":
    # Ensure directory exists
    target_dir = Path("knowledge_base/fssai_data")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    print("Downloading actual FSSAI Regulations...")
    
    documents = [
        # Food Product Standards and Food Additives (Compendium)
        {
            "url": "https://www.fssai.gov.in/upload/uploadfiles/files/Compendium_Food_Additives_Regulations_08_09_2020-compressed.pdf",
            "filename": "Food_Additives_Regulations.pdf"
        },
        # Prohibition and Restriction on Sales (Compendium)
        {
            "url": "https://www.fssai.gov.in/upload/uploadfiles/files/Compendium_Prohibition_Restriction_Sales_08_09_2020.pdf",
            "filename": "Prohibition_and_Restriction_Regulations.pdf"
        }
    ]
    
    for doc in documents:
        target_path = target_dir / doc["filename"]
        try:
            download_file(doc["url"], target_path)
        except Exception as e:
            print(f"Failed to download {doc['filename']}. Attempting alternative URL format... -> {e}")
            try:
                # Try with -compressed suffix if it failed
                alt_url = doc["url"].replace(".pdf", "-compressed.pdf")
                if "compressed" not in doc["url"]:
                    download_file(alt_url, target_path)
            except Exception as e2:
                print(f"Alternative URL also failed. \nPlease download manually from fssai.gov.in and save as {doc['filename']}")

    print("\nDownload script complete.")

