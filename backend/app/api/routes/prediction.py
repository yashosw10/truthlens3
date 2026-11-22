from fastapi import APIRouter, UploadFile, File, HTTPException
import shutil
import os
import tempfile
from app.schemas.response import PredictionResponse
from app.services.prediction_service import PredictionService
from app.services.metadata_service import extract_metadata

router = APIRouter()

@router.post("/predict", response_model=PredictionResponse)
async def predict_image(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Invalid file type. Only PNG, JPG, JPEG are allowed.")
        
    try:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
            
        # Extract metadata
        metadata = extract_metadata(tmp_path)
        
        # Run prediction
        result = PredictionService.predict(tmp_path)
        
        # Cleanup
        os.unlink(tmp_path)
        
        return PredictionResponse(
            probability=result['probability'],
            classification=result['class'],
            heatmap_base64=result.get('heatmap_base64'),
            metadata=metadata
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
