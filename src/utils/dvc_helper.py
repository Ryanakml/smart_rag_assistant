from pathlib import Path
import subprocess
from typing import List


def dvc_add(paths: List[str]):
    for p in paths:
        subprocess.run(["dvc", "add", p], check=False)


def dvc_commit(message: str = "Update data and embeddings"):
    subprocess.run(["git", "add", "."], check=False)
    subprocess.run(["git", "commit", "-m", message], check=False)


def dvc_push():
    subprocess.run(["dvc", "push"], check=False)


def ensure_dvc_initialized():
    if not Path('.dvc').exists():
        subprocess.run(["dvc", "init"], check=False)
