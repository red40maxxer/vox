"""usage: upload.py BUNDLE_DIR [REPO_ID]  — creates the public model repo if needed, prints the commit sha."""
import sys

from huggingface_hub import HfApi

folder = sys.argv[1]
repo = sys.argv[2] if len(sys.argv) > 2 else "0utsideness/pocket-tts-onnx-q4"
api = HfApi()
api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
info = api.upload_folder(repo_id=repo, folder_path=folder, commit_message="Pocket TTS English: q4 (webgpu) + int8 (wasm)")
print(info.oid)
