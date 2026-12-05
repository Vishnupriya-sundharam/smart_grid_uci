"""Thin MLflow wrapper: nested runs, artifacts, model logging and the Model Registry.

If MLflow is not installed the tracker falls back to writing JSON run records
under mlruns/offline_runs/ so the pipeline still runs end to end.
"""
from __future__ import annotations

import json
import os
import shutil
import uuid
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

# Use SQLAlchemy's pure-Python code instead of its compiled Cython DLLs. Windows
# Application Control / Smart App Control can block those DLLs
# ("DLL load failed ... An Application Control policy has blocked this file").
os.environ.setdefault("DISABLE_SQLALCHEMY_CEXT_RUNTIME", "1")

from utils.config import EXPERIMENT_NAME, MLFLOW_SQLITE_URI, MLRUNS_DIR  # noqa: E402

try:
    import mlflow
    import mlflow.sklearn
    from mlflow.tracking import MlflowClient

    HAS_MLFLOW = True
except ImportError:  # pragma: no cover
    HAS_MLFLOW = False


def resolve_tracking_uri() -> str:
    """Pick the tracking backend in this order:
    1. the MLFLOW_TRACKING_URI environment variable, if set
    2. SQLite (mlflow.db), if SQLAlchemy can be imported
    3. the plain file store in mlruns/, which needs no SQLAlchemy at all
    """
    env = os.getenv("MLFLOW_TRACKING_URI")
    if env:
        return env
    try:
        import sqlalchemy  # noqa: F401
        return MLFLOW_SQLITE_URI
    except Exception as exc:  # ImportError or a blocked DLL (OSError)
        print(f"[tracking] SQLite backend unavailable ({type(exc).__name__}: {str(exc)[:90]}) "
              f"- using the file store in {MLRUNS_DIR}")
        return MLRUNS_DIR.resolve().as_uri()


class ExperimentTracker:
    def __init__(self, experiment_name: str = EXPERIMENT_NAME, tracking_uri: str | None = None):
        self.enabled = HAS_MLFLOW
        self.experiment_name = experiment_name
        self._stack: list[dict] = []
        MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
        if self.enabled:
            try:
                self._init_mlflow(tracking_uri or resolve_tracking_uri())
            except Exception as exc:  # never let tracking problems stop training
                print(f"[tracking] MLflow could not start ({type(exc).__name__}: {exc}) - falling back to offline logging")
                self.enabled = False
        if not self.enabled:
            self.offline_dir = MLRUNS_DIR / "offline_runs"
            self.offline_dir.mkdir(parents=True, exist_ok=True)
            print("[tracking] writing offline JSON run records to", self.offline_dir)

    def _init_mlflow(self, uri: str) -> None:
        mlflow.set_tracking_uri(uri)
        if mlflow.get_experiment_by_name(self.experiment_name) is None:
            # with SQLite, keep artifacts in mlruns/; the file store does that by itself
            location = MLRUNS_DIR.resolve().as_uri() if uri.startswith("sqlite") else None
            mlflow.create_experiment(self.experiment_name, artifact_location=location)
        mlflow.set_experiment(self.experiment_name)
        self.client = MlflowClient()
        self.tracking_uri = uri
        ui_store = "sqlite:///mlflow.db" if uri.startswith("sqlite") else "./mlruns"
        print(f"[tracking] MLflow backend: {uri}\n[tracking] view runs with:  mlflow ui --backend-store-uri {ui_store}")

    # ---------------------------------------------------------------- runs
    @contextmanager
    def start_run(self, run_name: str, nested: bool = False, tags: dict | None = None):
        if self.enabled:
            with mlflow.start_run(run_name=run_name, nested=nested, tags=tags or {}) as run:
                yield run.info.run_id
            return
        run_id = uuid.uuid4().hex[:12]
        record = {
            "run_id": run_id,
            "run_name": run_name,
            "parent": self._stack[-1]["run_id"] if self._stack else None,
            "tags": tags or {},
            "params": {},
            "metrics": {},
            "artifacts": [],
            "start": datetime.now().isoformat(),
        }
        self._stack.append(record)
        try:
            yield run_id
        finally:
            rec = self._stack.pop()
            rec["end"] = datetime.now().isoformat()
            (self.offline_dir / f"{rec['run_name']}_{run_id}.json").write_text(json.dumps(rec, indent=2, default=str))

    # ---------------------------------------------------------------- logging
    def log_params(self, params: dict) -> None:
        params = {k: str(v)[:500] for k, v in params.items()}
        if self.enabled:
            mlflow.log_params(params)
        elif self._stack:
            self._stack[-1]["params"].update(params)

    def log_metrics(self, metrics: dict) -> None:
        metrics = {k: float(v) for k, v in metrics.items() if v is not None}
        if self.enabled:
            mlflow.log_metrics(metrics)
        elif self._stack:
            self._stack[-1]["metrics"].update(metrics)

    def set_tags(self, tags: dict) -> None:
        if self.enabled:
            mlflow.set_tags(tags)
        elif self._stack:
            self._stack[-1]["tags"].update(tags)

    def log_artifact(self, path: str | Path, artifact_path: str | None = None) -> None:
        if self.enabled:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
        elif self._stack:
            dest = self.offline_dir / self._stack[-1]["run_id"]
            dest.mkdir(exist_ok=True)
            shutil.copy(path, dest / Path(path).name)
            self._stack[-1]["artifacts"].append(str(dest / Path(path).name))

    def log_model(self, model, name: str = "model", input_example=None) -> str | None:
        """Log a scikit-learn compatible model; returns its model URI."""
        if not self.enabled:
            return None
        try:
            info = mlflow.sklearn.log_model(model, name=name, input_example=input_example)
        except TypeError:  # MLflow 2.x
            info = mlflow.sklearn.log_model(model, artifact_path=name, input_example=input_example)
        return info.model_uri

    # ---------------------------------------------------------------- registry
    def register_model(self, model_uri: str | None, registered_name: str, alias: str = "champion", tags: dict | None = None):
        if not self.enabled or model_uri is None:
            return None
        try:
            mv = mlflow.register_model(model_uri, registered_name)
            self.client.set_registered_model_alias(registered_name, alias, mv.version)
            for k, v in (tags or {}).items():
                self.client.set_model_version_tag(registered_name, mv.version, k, str(v))
            print(f"[registry] {registered_name} v{mv.version} -> alias '{alias}'")
            return mv.version
        except Exception as exc:  # registry unavailable on this backend
            print(f"[registry] could not register {registered_name}: {exc}")
            return None