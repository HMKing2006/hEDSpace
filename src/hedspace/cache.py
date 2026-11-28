"""Deterministic config-hashed artifact caching with optional GCS bucket sync."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _canonical_json(obj: Any) -> str:
    """Serialize nested configuration dicts/lists deterministically."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def make_run_id(config: dict[str, Any]) -> str:
    """Build a deterministic run ID from stage, model, fold, and canonical config hash."""
    digest = hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()[:12]
    stage = config.get("stage", "sX")
    model = str(config.get("model", "model")).replace(" ", "_")
    fold = config.get("outer_fold", "all")
    return f"stage{stage}_{model}_fold{fold}_{digest}"


def _parse_gcs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got {uri!r}")
    without = uri[5:]
    bucket, _, prefix = without.partition("/")
    return bucket, prefix.rstrip("/")


class ArtifactStore:
    """Manages local ``outputs/`` cache and optional GCS persistence for resumable runs."""

    def __init__(self, local_root: str | Path, gcs_prefix: str | None = None) -> None:
        self.local_root = Path(local_root)
        self.runs_dir = self.local_root / "runs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.gcs_prefix = gcs_prefix.rstrip("/") if gcs_prefix else None
        self._gcs_client = None

    def _get_gcs_client(self):
        if self._gcs_client is None:
            from google.cloud import storage  # lazy import

            self._gcs_client = storage.Client()
        return self._gcs_client

    def run_dir(self, run_id: str) -> Path:
        path = self.runs_dir / run_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _gcs_blob_path(self, rel_path: str) -> tuple[str, str]:
        assert self.gcs_prefix is not None
        bucket, prefix = _parse_gcs_uri(self.gcs_prefix)
        blob_name = f"{prefix}/{rel_path.lstrip('/')}" if prefix else rel_path.lstrip("/")
        return bucket, blob_name

    def upload_file(self, local_path: Path, rel_path: str) -> None:
        if not self.gcs_prefix:
            return
        bucket_name, blob_name = self._gcs_blob_path(rel_path)
        client = self._get_gcs_client()
        bucket = client.bucket(bucket_name)
        bucket.blob(blob_name).upload_from_filename(str(local_path))

    def download_file_if_exists(self, rel_path: str, local_path: Path) -> bool:
        if not self.gcs_prefix:
            return False
        bucket_name, blob_name = self._gcs_blob_path(rel_path)
        client = self._get_gcs_client()
        bucket = client.bucket(bucket_name)
        blob = bucket.blob(blob_name)
        if not blob.exists():
            return False
        local_path.parent.mkdir(parents=True, exist_ok=True)
        blob.download_to_filename(str(local_path))
        return True

    def run_exists(self, run_id: str) -> bool:
        """Return True if ``metrics.json`` and ``config.json`` exist locally (or pull from GCS)."""
        rdir = self.runs_dir / run_id
        metrics_local = rdir / "metrics.json"
        config_local = rdir / "config.json"
        if metrics_local.exists() and config_local.exists():
            return True
        if self.gcs_prefix:
            got_m = self.download_file_if_exists(f"runs/{run_id}/metrics.json", metrics_local)
            got_c = self.download_file_if_exists(f"runs/{run_id}/config.json", config_local)
            if got_m and got_c:
                # Best-effort sync of optional companion artifacts
                for optional_name in (
                    "oof_predictions.parquet",
                    "feature_importance.parquet",
                    "model.joblib",
                    "model.pt",
                ):
                    self.download_file_if_exists(
                        f"runs/{run_id}/{optional_name}", rdir / optional_name
                    )
                return True
        return False

    def save_json(self, run_id: str, filename: str, payload: dict[str, Any]) -> Path:
        rdir = self.run_dir(run_id)
        out = rdir / filename
        out.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n")
        self.upload_file(out, f"runs/{run_id}/{filename}")
        return out

    def load_json(self, run_id: str, filename: str) -> dict[str, Any]:
        path = self.runs_dir / run_id / filename
        if not path.exists():
            self.download_file_if_exists(f"runs/{run_id}/{filename}", path)
        return json.loads(path.read_text())

    def save_parquet(self, run_id: str, filename: str, df: Any) -> Path:
        rdir = self.run_dir(run_id)
        out = rdir / filename
        df.to_parquet(out, index=False)
        self.upload_file(out, f"runs/{run_id}/{filename}")
        return out

    def save_root_parquet(self, filename: str, df: Any) -> Path:
        self.local_root.mkdir(parents=True, exist_ok=True)
        out = self.local_root / filename
        df.to_parquet(out, index=False)
        self.upload_file(out, filename)
        return out
