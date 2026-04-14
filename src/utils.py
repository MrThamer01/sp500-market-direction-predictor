import logging
import pathlib

import joblib

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(name)-25s  %(levelname)-8s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def get_model_path() -> pathlib.Path:
    MODELS_DIR.mkdir(exist_ok=True)
    return MODELS_DIR / "trained_model.joblib"


def save_model(model, path: pathlib.Path | None = None) -> pathlib.Path:
    path = path or get_model_path()
    path.parent.mkdir(exist_ok=True)
    joblib.dump(model, path)
    logging.getLogger(__name__).info("Model saved to %s", path)
    return path


def load_model(path: pathlib.Path | None = None):
    path = path or get_model_path()
    if not path.exists():
        raise FileNotFoundError(f"No model found at {path}")
    model = joblib.load(path)
    logging.getLogger(__name__).info("Model loaded from %s", path)
    return model


def format_date(dt) -> str:
    """Return a human-readable date string."""
    import pandas as pd
    if isinstance(dt, pd.Timestamp):
        return dt.strftime("%B %d, %Y")
    return str(dt)
