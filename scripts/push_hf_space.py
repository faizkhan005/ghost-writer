"""Deploy the Ghost Writer app (API + review screen + reader) to a Hugging Face Space.

Stages only what the app needs (backend package, LM seed text, demo page, the Space's
Dockerfile and card), uploads it to a Docker Space, and sets the Space's settings.
The Space then builds and starts on its own. Used by .github/workflows/deploy-app-hf.yml.

Environment:
  HF_TOKEN             Hugging Face token with WRITE access (required)
  HF_SPACE             Space id, default <your-hf-user>/ghost-writer
  GW_READER_MODEL      reader on the Hub, default grascii/gregg-vision-v0.2.1
  MODAL_TOKEN_ID       } if both are set, the Space calls the Qwen checker on Modal;
  MODAL_TOKEN_SECRET   } otherwise the checker is off (the page still reads)

  python scripts/push_hf_space.py --dry-run   # stage only, print the file list
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_READER = "grascii/gregg-vision-v0.2.1"
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", ".pytest_cache", "tests")


def stage(dest: Path) -> list[str]:
    shutil.copy2(ROOT / "deploy" / "hf-space" / "Dockerfile", dest / "Dockerfile")
    shutil.copy2(ROOT / "deploy" / "hf-space" / "README.md", dest / "README.md")
    shutil.copy2(ROOT / "LICENSE", dest / "LICENSE")
    (dest / "backend").mkdir()
    shutil.copy2(ROOT / "backend" / "pyproject.toml", dest / "backend" / "pyproject.toml")
    shutil.copytree(ROOT / "backend" / "ghostwriter", dest / "backend" / "ghostwriter", ignore=SKIP)
    for sub in ("lm", "demo"):
        shutil.copytree(ROOT / "data" / sub, dest / "data" / sub, ignore=SKIP)
    return sorted(str(p.relative_to(dest)).replace("\\", "/") for p in dest.rglob("*") if p.is_file())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="stage and list files, upload nothing")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        files = stage(Path(tmp))
        print(f"staged {len(files)} files:")
        for f in files:
            print("  ", f)
        if args.dry_run:
            return 0

        from huggingface_hub import HfApi

        token = os.environ.get("HF_TOKEN", "")
        if not token:
            print("HF_TOKEN is not set", file=sys.stderr)
            return 1
        api = HfApi(token=token)
        space = os.environ.get("HF_SPACE") or f"{api.whoami()['name']}/ghost-writer"
        api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)

        reader = os.environ.get("GW_READER_MODEL") or DEFAULT_READER
        modal_id = os.environ.get("MODAL_TOKEN_ID", "")
        modal_secret = os.environ.get("MODAL_TOKEN_SECRET", "")
        checker = "modal" if modal_id and modal_secret else "off"
        api.add_space_variable(space, "GW_READER_MODEL", reader)
        api.add_space_variable(space, "GW_CHECKER", checker)
        if checker == "modal":
            api.add_space_secret(space, "MODAL_TOKEN_ID", modal_id)
            api.add_space_secret(space, "MODAL_TOKEN_SECRET", modal_secret)

        api.upload_folder(folder_path=tmp, repo_id=space, repo_type="space",
                          commit_message="Deploy from GitHub",
                          delete_patterns=["backend/**", "data/**"])
        print(f"reader: {reader}")
        print(f"checker: {checker}")
        print(f"Space: https://huggingface.co/spaces/{space}")
        print(f"App:   https://{space.replace('/', '-').replace('_', '-').lower()}.hf.space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
