import sys
from pathlib import Path

# Ensure ML package is reachable
base_dir = Path(__file__).parent.parent.parent.parent.absolute()
if str(base_dir) not in sys.path:
    sys.path.insert(0, str(base_dir))

from ml.inference.predictor import TruthLensPredictor

class PredictionService:
    _instance = None
    
    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            # We use EXP3 model for now as the champion
            model_path = base_dir / "experiments" / "EXP3" / "best_model.pth"
            config_path = base_dir / "experiments" / "EXP3" / "config_used.yaml"
            
            print(f"Initializing TruthLensPredictor...")
            print(f"Model: {model_path}")
            print(f"Config: {config_path}")
            
            cls._instance = TruthLensPredictor(
                model_path=model_path,
                config_path=config_path,
                device="cuda" # or cpu
            )
        return cls._instance

    @classmethod
    def predict(cls, image_path: str):
        predictor = cls.get_instance()
        return predictor.predict(image_path)
