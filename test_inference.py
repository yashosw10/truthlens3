import sys
from pathlib import Path

sys.path.insert(0, r"e:\truthlens3")
from ml.inference.predictor import TruthLensPredictor

def main():
    model_path = r"e:\truthlens3\experiments\E2\best_model.pth"
    config_path = r"e:\truthlens3\experiments\E2\config.yaml"
    img_path = r"e:\truthlens3\datasets\processed\exp3\test\ai_generated\train_Midjourney_10003.jpg"
    
    print("Loading predictor...")
    predictor = TruthLensPredictor(model_path=model_path, config_path=config_path)
    
    print(f"Running prediction on {img_path}...")
    result = predictor.predict(img_path)
    
    print("Prediction Result:")
    print(f"  Probability: {result.get('probability', 'N/A')}")
    print(f"  Class: {result.get('class', 'N/A')}")
    print(f"  Heatmap Base64 present: {'heatmap_base64' in result and len(result['heatmap_base64']) > 100}")
    
if __name__ == "__main__":
    main()
