import os
import requests

def download_dataset():
    urls = [
        "https://raw.githubusercontent.com/nelson-wu/employee-attrition-ml/master/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "https://raw.githubusercontent.com/nelson-wu/employee-attrition-ml/main/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "https://raw.githubusercontent.com/Ansu-John/IBM-HR-Analytics-Employee-Attrition/master/WA_Fn-UseC_-HR-Employee-Attrition.csv",
        "https://raw.githubusercontent.com/SayamAlt/Employee-Attrition-Prediction/main/WA_Fn-UseC_-HR-Employee-Attrition.csv",
    ]
    data_dir = "data"
    os.makedirs(data_dir, exist_ok=True)
    dest_path = os.path.join(data_dir, "WA_Fn-UseC_-HR-Employee-Attrition.csv")
    
    downloaded = False
    for url in urls:
        print(f"Trying to download dataset from: {url}")
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                with open(dest_path, "wb") as f:
                    f.write(response.content)
                print(f"Successfully downloaded dataset to {dest_path}")
                print(f"File size: {os.path.getsize(dest_path)} bytes")
                downloaded = True
                break
            else:
                print(f"Failed with status code: {response.status_code}")
        except Exception as e:
            print(f"Error downloading from {url}: {e}")
            
    if not downloaded:
        raise RuntimeError("Failed to download dataset from all attempted URLs.")

if __name__ == "__main__":
    download_dataset()
