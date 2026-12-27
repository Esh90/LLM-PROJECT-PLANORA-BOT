"""Upload the released model (models/final) and its model card to the Hugging Face Hub.

Reads HF_TOKEN from .env and never prints it.

  python scripts/upload_hf.py --repo urdu-qwen2.5-0.5b-instruct
"""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def token():
    for line in open(os.path.join(ROOT, ".env"), encoding="utf-8-sig"):
        k, _, v = line.strip().partition("=")
        if k == "HF_TOKEN" and v:
            return v.strip().strip('"')
    raise SystemExit("HF_TOKEN missing from .env")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="urdu-qwen2.5-0.5b-instruct")
    ap.add_argument("--private", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi
    api = HfApi(token=token())
    user = api.whoami()["name"]
    repo_id = f"{user}/{a.repo}"
    api.create_repo(repo_id, private=a.private, exist_ok=True)
    api.upload_folder(folder_path=os.path.join(ROOT, "models", "final"), repo_id=repo_id,
                      commit_message="Upload Urdu-Qwen 0.5B (S2: CPT 100M tokens + bilingual SFT)")
    card = open(os.path.join(ROOT, "report", "MODEL_CARD.md"), encoding="utf-8").read().replace("REPO_ID", repo_id)
    api.upload_file(path_or_fileobj=card.encode("utf-8"), path_in_repo="README.md",
                    repo_id=repo_id, commit_message="Add model card")
    print(f"https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
