"""Log results/final_r2_metrics.json (v2.1, 5-member ensemble) to MLflow and register the served build.

Idempotent: a rerun with the same JSON is a no-op. Reads Hugging Face metadata only (no upload).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

METRICS = ROOT / "results" / "final_r2_metrics.json"
ENSEMBLE = ROOT / "models" / "ensemble"
HF_REPO = "Yasir-Alazmi/skin-lesion-convnext-ensemble"
MODEL_NAME = "skin-lesion-ensemble"
CAVEAT = (
    "Test metrics belong to the 5-member v2.1 ensemble (results/final_r2_metrics.json). "
    "The served build (HF ONNX files listed in the manifest) has 4 members and has not been "
    "scored on the test set. Research only, not a medical device."
)


def _class_order():
    cfg = ENSEMBLE / "ensemble_config.json"
    if cfg.exists():
        return json.loads(cfg.read_text(encoding="utf-8")).get("class_order")
    return None


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def flatten(d, prefix="") -> dict:
    """Nested dict -> {dotted.key: float}; ci95 pairs become .lo/.hi, bias lists use class names."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        elif isinstance(v, list) and len(v) == 2 and prefix == "ci95.":
            out[key + ".lo"], out[key + ".hi"] = v
        elif isinstance(v, list):
            names = _class_order()
            for i, x in enumerate(v):
                if _num(x):
                    out[f"{key}.{names[i] if names and len(names) == len(v) else i}"] = x
        elif _num(v):
            out[key] = v
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    from huggingface_hub import HfApi

    from src import tracking

    mlflow = tracking.setup()
    if mlflow is None:
        print("mlflow is not installed (pip install '.[tracking]')")
        return 1
    client = mlflow.MlflowClient()
    sha = _sha256(METRICS)
    found = mlflow.search_runs(filter_string=f"tags.metrics_sha256 = '{sha}'", max_results=1)
    if not found.empty:
        run_id = found.run_id[0]
        if client.search_model_versions(f"run_id = '{run_id}'"):
            print("already logged")
            return 0
        # The run was logged but registration failed last time: register it now.
        return register(client, mlflow, run_id, mlflow.get_run(run_id).data.tags)

    info = HfApi().model_info(HF_REPO, files_metadata=True)
    onnx = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.rfilename.endswith(".onnx")}
    for name, want in onnx.items():
        local = ENSEMBLE / name
        if local.exists():
            if _sha256(local) != want:
                sys.exit(f"{name}: local file differs from HF LFS sha256")
    manifest = {"repo": HF_REPO, "revision": info.sha, "onnx_sha256": onnx}
    tags = {
        "ensemble_members": "5",
        "served_members": "4",
        "metrics_sha256": sha,
        "hf_repo": HF_REPO,
        "hf_revision": info.sha,
        "caveat": CAVEAT,
    }

    with mlflow.start_run(run_name="v2.1-test-eval", tags=tags) as run:
        mlflow.log_metrics(flatten(json.loads(METRICS.read_text(encoding="utf-8"))))
        mlflow.log_artifact(str(METRICS))
        mlflow.log_dict(manifest, "manifest/manifest.json")
    return register(client, mlflow, run.info.run_id, tags)


def register(client, mlflow, run_id: str, tags: dict) -> int:
    tags = {k: tags[k] for k in ("ensemble_members", "served_members", "metrics_sha256",
                                 "hf_repo", "hf_revision", "caveat")}
    try:
        client.create_registered_model(MODEL_NAME, description=CAVEAT)
    except mlflow.exceptions.MlflowException as e:
        if "already exists" not in str(e):
            raise
    mv = client.create_model_version(
        MODEL_NAME, source=f"runs:/{run_id}/manifest", run_id=run_id, description=CAVEAT, tags=tags
    )
    client.set_registered_model_alias(MODEL_NAME, "production", mv.version)
    print(f"logged run {run_id}; {MODEL_NAME} v{mv.version} -> alias production")
    return 0


if __name__ == "__main__":
    sys.exit(main())
