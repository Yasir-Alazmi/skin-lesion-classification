"""
Deploy the Gradio demo to the Hugging Face Space, or check it against local ``serving/``.

    HF_TOKEN=... python scripts/deploy_space.py            # replace the Space contents
    python scripts/deploy_space.py --check                 # Space parity -> results/space_parity.json

Deploy uploads exactly the files in ``space_files()`` and deletes every other file in the Space
(except ``.gitattributes``). ``--check`` sends the 7 sample images to the live Space and compares the
top class with the local ONNX ensemble (``models/ensemble`` or ``ENSEMBLE_DIR``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SPACE = "Yasir-Alazmi/tashkhees-skin-lesion"


def space_files() -> dict[str, Path]:
    """Path in the Space -> local file."""
    files = {
        "app.py": ROOT / "app.py",
        "README.md": ROOT / "space" / "README.md",
        "requirements.txt": ROOT / "space" / "requirements.txt",
        "results/final_r2_metrics.json": ROOT / "results" / "final_r2_metrics.json",
    }
    for name in ("__init__.py", "model.py", "preprocess.py"):  # not serving/app.py (FastAPI)
        files[f"serving/{name}"] = ROOT / "serving" / name
    for p in sorted((ROOT / "data" / "samples").glob("sample_*.jpg")):
        files[f"data/samples/{p.name}"] = p
    return files


def deploy() -> None:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    api = HfApi()  # token from HF_TOKEN
    files = space_files()
    stale = [f for f in api.list_repo_files(SPACE, repo_type="space")
             if f not in files and f != ".gitattributes"]
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=str(v)) for k, v in files.items()]
    ops += [CommitOperationDelete(path_in_repo=f) for f in stale]
    info = api.create_commit(SPACE, ops, repo_type="space",
                             commit_message="Rebuild as Gradio Space running the real ONNX ensemble")
    print(f"uploaded {len(files)} files, deleted {len(stale)}: {info.commit_url}")


def check() -> int:
    import cv2
    from gradio_client import Client, handle_file

    import app

    client = Client(SPACE)
    rows = []
    for path in app.SAMPLES:
        local = app.classify(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()
        remote = client.predict(handle_file(str(path)), api_name="/classify")
        seconds = time.perf_counter() - t0
        rows.append({"image": path.name, "local_top": max(local, key=local.get),
                     "space_top": remote["label"], "space_seconds": round(seconds, 1)})
        print(rows[-1])
    agree = sum(r["local_top"] == r["space_top"] for r in rows)
    out = {"date": date.today().isoformat(), "space": SPACE, "agreement": f"{agree}/{len(rows)}",
           "note": "space_seconds = full client round trip per image (queue + inference)",
           "rows": rows}
    (ROOT / "results" / "space_parity.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out["agreement"])
    return 0 if agree == len(rows) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--check", action="store_true", help="compare the live Space with local serving/")
    sys.exit(check() if ap.parse_args().check else deploy())
