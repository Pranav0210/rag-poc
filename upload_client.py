"""
Module to test file uploads to a FastAPI server's /upload/ endpoint.
"""
import os
from typing import List
import requests

def upload_files_to_server(file_paths: List[str], server_url: str = "http://127.0.0.1:8000/upload/"):
    """
    Uploads a list of files to the FastAPI server's /upload/ endpoint.
    """
    files_to_upload = []
    
    for file_path in file_paths:
        if not os.path.exists(file_path):
            print(f"Warning: File not found, skipping: {file_path}")
            continue
            
        file_object = open(file_path, 'rb')
        filename = os.path.basename(file_path)
        
        # 'files' is the key matching the FastAPI parameter name
        files_to_upload.append(
            ('files', (filename, file_object, 'application/octet-stream'))
        )

    if not files_to_upload:
        print("No valid files to upload.")
        return

    print(f"Uploading {len(files_to_upload)} file(s) to {server_url}...")
    
    try:
        response = requests.post(server_url, files=files_to_upload)
        
        for _, (_, file_obj, _) in files_to_upload:
            file_obj.close()
            
        if response.status_code == 200:
            print("✅ Success! Server response:")
            print(response.json())
        else:
            print(f"❌ Error! Status code: {response.status_code}")
            try:
                print("Server error message:")
                print(response.json())
            except requests.exceptions.JSONDecodeError:
                print("Server response (raw):")
                print(response.text)
                
    except requests.exceptions.ConnectionError:
        print(f"❌ Connection Error: Could not connect to {server_url}.")
        print("   Please ensure your FastAPI server is running.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        for _, (_, file_obj, _) in files_to_upload:
            if not file_obj.closed:
                file_obj.close()

# --- Example Usage ---
if __name__ == "__main__":
    
    # 1. Create a sample text file
    if not os.path.exists("test_doc_1.txt"):
        with open("test_doc_1.txt", "w") as f:
            f.write("This is the first test document. It contains text about Python and FastAPI.")
    
    # 2. Add your own sample PDF (e.g., "test_doc_2.pdf")
    
    # 3. List the files you want to upload
    files_to_upload_list = ["test_doc_1.txt"] # Add "test_doc_2.pdf" when ready
    
    # 4. Call the function
    upload_files_to_server(files_to_upload_list)