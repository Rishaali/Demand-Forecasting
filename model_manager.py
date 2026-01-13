import joblib
from pathlib import Path

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

class ModelManager:
    def __init__(self, model_dir=MODELS_DIR):
        self.model_dir = Path(model_dir)

    def save_model(self, model, name: str):
        path = self.model_dir / f"{name}.joblib"
        joblib.dump(model, path)
        return path

    def load_model(self, name: str):
        path = self.model_dir / f"{name}.joblib"
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {path}")
        return joblib.load(path)
