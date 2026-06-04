from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import os
import tempfile
import logging
import json
from typing import Dict, List, Optional
import uvicorn

from training import CryAnalysisTrainer
from prediction import CryAnalysisPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Cry Analysis API",
    description="A production-ready API for infant cry analysis and classification",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
trainer = None
predictor = None
training_status = {
    "status": "not_started",
    "dataset_path": None,
    "current_step": None,
    "results": None,
    "error": None
}

@app.on_event("startup")
async def startup_event():
    """Initialize the application on startup."""
    global trainer, predictor
    
    logger.info("Starting Cry Analysis API...")
    
    # Initialize predictor
    try:
        predictor = CryAnalysisPredictor()
        if predictor.load_models():
            logger.info("Models loaded successfully")
        else:
            logger.warning("No pre-trained models found. Training endpoint will be available after training.")
    except Exception as e:
        logger.error(f"Error initializing predictor: {e}")
    
    logger.info("API startup complete")

@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": "Cry Analysis API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "train": "/train",
            "predict": "/predict",
            "models": "/models"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "models_loaded": predictor is not None and len(predictor.get_available_models()) > 0 if predictor else False,
        "available_models": predictor.get_available_models() if predictor else []
    }

@app.get("/models")
async def get_models():
    """Get information about available models."""
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    
    try:
        model_info = predictor.get_model_info()
        return JSONResponse(content=model_info)
    except Exception as e:
        logger.error(f"Error getting model info: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.post("/train")
async def start_training(dataset_path: str = None):
    """
    Start training the cry analysis models.
    
    Args:
        dataset_path: Path to the dataset directory. If None, uses environment variable.
    
    Returns:
        Status information about the training process
    """
    global trainer, training_status
    
    # Determine dataset path
    if dataset_path is None:
        dataset_path = os.environ.get("DATASET_PATH", "./kaggle_dataset/extracted")
    
    # Check if dataset exists
    if not os.path.exists(dataset_path):
        raise HTTPException(
            status_code=400,
            detail=f"Dataset not found at: {dataset_path}"
        )
    
    # Initialize trainer
    try:
        trainer = CryAnalysisTrainer(dataset_path)
        training_status = {
            "status": "started",
            "dataset_path": dataset_path,
            "current_step": "loading_dataset",
            "results": None,
            "error": None
        }
        
        # Start training in a separate process or thread
        # For simplicity, we'll run it synchronously here
        logger.info("Starting training process...")
        
        # Run training
        results = trainer.train_all_models()
        
        # Save models
        saved_paths = trainer.save_models()
        
        # Update status
        training_status = {
            "status": "completed",
            "dataset_path": dataset_path,
            "current_step": "completed",
            "results": {
                "model_accuracies": results,
                "saved_models": saved_paths
            },
            "error": None
        }
        
        # Reload predictor with new models
        if predictor:
            predictor.load_models()
        
        return training_status
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        training_status = {
            "status": "failed",
            "dataset_path": dataset_path,
            "current_step": "error",
            "results": None,
            "error": str(e)
        }
        
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/predict")
async def predict_cry(
    file: UploadFile = File(...),
    model_name: str = "stacking"
):
    """
    Predict the cry type for an uploaded audio file.
    
    Args:
        file: Uploaded audio file (WAV format)
        model_name: Name of the model to use ('stacking', 'random_forest', 'xgboost', 'dnn')
    
    Returns:
        Prediction results
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    
    # Check if model is available
    if model_name not in predictor.get_available_models():
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_name}' not available. Available models: {predictor.get_available_models()}"
        )
    
    # Check file extension
    if not file.filename.lower().endswith('.wav'):
        raise HTTPException(
            status_code=400,
            detail="Only WAV files are supported"
        )
    
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_file_path = temp_file.name
        
        # Validate audio file
        validation = predictor.validate_audio_file(temp_file_path)
        if not validation['valid']:
            os.unlink(temp_file_path)  # Clean up
            raise HTTPException(
                status_code=400,
                detail=f"Invalid audio file: {validation['error']}"
            )
        
        # Make prediction
        result = predictor.predict_single_file(temp_file_path, model_name)
        
        # Clean up temporary file
        os.unlink(temp_file_path)
        
        return result
        
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        # Clean up in case of error
        if 'temp_file_path' in locals():
            try:
                os.unlink(temp_file_path)
            except:
                pass
        
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch")
async def predict_batch(
    files: List[UploadFile] = File(...),
    model_name: str = "stacking"
):
    """
    Predict cry types for multiple uploaded audio files.
    
    Args:
        files: List of uploaded audio files (WAV format)
        model_name: Name of the model to use
    
    Returns:
        List of prediction results
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor not initialized")
    
    # Check if model is available
    if model_name not in predictor.get_available_models():
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model_name}' not available. Available models: {predictor.get_available_models()}"
        )
    
    # Validate all files are WAV
    for file in files:
        if not file.filename.lower().endswith('.wav'):
            raise HTTPException(
                status_code=400,
                detail=f"All files must be WAV format. Found: {file.filename}"
            )
    
    try:
        # Save all files temporarily
        temp_paths = []
        for file in files:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.wav') as temp_file:
                content = await file.read()
                temp_file.write(content)
                temp_paths.append(temp_file.name)
        
        # Make predictions
        results = []
        for temp_path in temp_paths:
            try:
                result = predictor.predict_single_file(temp_path, model_name)
                results.append(result)
            except Exception as e:
                results.append({
                    'file_path': temp_path,
                    'error': str(e),
                    'model': model_name
                })
            finally:
                # Clean up
                try:
                    os.unlink(temp_path)
                except:
                    pass
        
        return results
        
    except Exception as e:
        logger.error(f"Batch prediction failed: {e}")
        # Clean up in case of error
        for temp_path in temp_paths:
            try:
                os.unlink(temp_path)
            except:
                pass
        
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/training/status")
async def get_training_status():
    """Get current training status."""
    return training_status

if __name__ == "__main__":
    # Use PORT environment variable if available, otherwise default to 8000
    port = int(os.environ.get("PORT", 8000))
    
    logger.info(f"Starting Cry Analysis API on port {port}")
    
    # Create models directory if it doesn't exist
    os.makedirs("models", exist_ok=True)
    
    uvicorn.run(app, host="0.0.0.0", port=port)