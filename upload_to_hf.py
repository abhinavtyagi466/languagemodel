import os
from huggingface_hub import HfApi, login

print("--- Synapse Model Uploader ---")
print("Uploading to Hugging Face...")

# 1. Login (Token maange ga agar saved nahi hai)
# Agar token environment variable me nahi hai, to input lelo
token = os.environ.get("HF_TOKEN")
if not token:
    token = input("Enter your Hugging Face Write Token: ")

login(token=token, add_to_git_credential=True)

# 2. Configuration
model_path = "synapse-trained-q4.gguf"
repo_id = input("Enter new Repo ID (e.g., your_username/synapse-slm): ")

# 3. Upload
api = HfApi()
print(f"\nCreating repo: {repo_id}...")
api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)

print(f"Uploading {model_path}...")
api.upload_file(
    path_or_fileobj=model_path,
    path_in_repo=model_path,
    repo_id=repo_id,
    repo_type="model"
)

print(f"\nSuccess! Model is live at: https://huggingface.co/{repo_id}")
