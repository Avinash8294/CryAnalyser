import os
import numpy as np
import librosa
import pickle
import logging
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler, LabelEncoder

from feature_extraction import extract_features, augment_audio

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CryAnalysisPredictor:
    def __init__(self, models_dir: str = "models"):
        """
        Initialize the predictor with models directory.
        
        Args:
            models_dir: Directory containing saved models
        """
        self.models_dir = models_dir
        self.models = {}
        self.scaler = None
        self.label_encoder = None
        self.feature_metadata = None
        
        logger.info(f"Predictor initialized with models directory: {models_dir}")
    
    def load_models(self) -> bool:
        """
        Load all saved models and artifacts.
        
        Returns:
            True if models were loaded successfully, False otherwise
        """
        try:
            logger.info("Loading saved models and artifacts...")
            
            # Load traditional ML models and artifacts
            artifacts_path = os.path.join(self.models_dir, 'cry_analysis_artifacts.pkl')
            if os.path.exists(artifacts_path):
                with open(artifacts_path, 'rb') as f:
                    ml_artifacts = pickle.load(f)
                
                self.models['stacking'] = ml_artifacts['stacking_model']
                self.models['random_forest'] = ml_artifacts['random_forest']
                self.models['xgboost'] = ml_artifacts['xgboost']
                self.scaler = ml_artifacts['scaler']
                self.label_encoder = ml_artifacts['label_encoder']
                self.feature_metadata = ml_artifacts['feature_metadata']
                
                logger.info("Loaded traditional ML models and artifacts")
            
            # Load DNN model
            dnn_path = os.path.join(self.models_dir, 'cry_analysis_dnn.keras')
            if os.path.exists(dnn_path):
                import tensorflow as tf
                self.models['dnn'] = tf.keras.models.load_model(dnn_path)
                logger.info("Loaded DNN model")
            
            # Validate loaded components
            if self.scaler is None:
                raise ValueError("Scaler not found in loaded artifacts")
            if self.label_encoder is None:
                raise ValueError("Label encoder not found in loaded artifacts")
            if self.feature_metadata is None:
                raise ValueError("Feature metadata not found in loaded artifacts")
            
            logger.info(f"Models loaded successfully. Available models: {list(self.models.keys())}")
            logger.info(f"Classes: {self.label_encoder.classes_}")
            logger.info(f"Feature count: {self.feature_metadata['feature_count']}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False
    
    def predict_single_file(self, audio_path: str, model_name: str = 'stacking') -> Dict:
        """
        Predict the cry type for a single audio file.
        
        Args:
            audio_path: Path to the audio file
            model_name: Name of the model to use ('stacking', 'random_forest', 'xgboost', 'dnn')
        
        Returns:
            Dictionary containing prediction results
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not available. Available models: {list(self.models.keys())}")
        
        logger.info(f"Processing audio file: {audio_path}")
        
        try:
            # Load and process audio
            signal, sr = librosa.load(audio_path, sr=22050, mono=True)
            
            # Extract features
            features = extract_features(signal, sr).reshape(1, -1)
            
            # Scale features
            features_scaled = self.scaler.transform(features)
            
            # Get model
            model = self.models[model_name]
            
            # Make prediction
            if model_name == 'dnn':
                # DNN returns probabilities
                predictions = model.predict(features_scaled)[0]
                pred_idx = np.argmax(predictions)
                confidence = float(predictions[pred_idx])
            else:
                # Traditional ML models
                pred_idx = model.predict(features_scaled)[0]
                if hasattr(model, 'predict_proba'):
                    predictions = model.predict_proba(features_scaled)[0]
                    confidence = float(predictions[pred_idx])
                else:
                    confidence = 1.0  # No confidence score for models without predict_proba
            
            # Get class label
            pred_label = self.label_encoder.inverse_transform([pred_idx])[0]
            
            # Get all confidence scores
            if hasattr(model, 'predict_proba') or model_name == 'dnn':
                if model_name == 'dnn':
                    confidences = {self.label_encoder.classes_[i]: float(predictions[i]) for i in range(len(predictions))}
                else:
                    confidences = {self.label_encoder.classes_[i]: float(predictions[i]) for i in range(len(predictions))}
            else:
                confidences = {self.label_encoder.classes_[i]: 1.0 if i == pred_idx else 0.0 for i in range(len(self.label_encoder.classes_))}
            
            # Sort confidences by score
            sorted_confidences = dict(sorted(confidences.items(), key=lambda x: -x[1]))
            
            result = {
                'model': model_name,
                'predicted_class': pred_label,
                'confidence': confidence,
                'all_confidences': sorted_confidences,
                'file_path': audio_path,
                'feature_count': self.feature_metadata['feature_count']
            }
            
            logger.info(f"Prediction completed - Class: {pred_label}, Confidence: {confidence:.4f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error predicting file {audio_path}: {e}")
            raise
    
    def predict_multiple_files(self, audio_paths: List[str], model_name: str = 'stacking') -> List[Dict]:
        """
        Predict cry types for multiple audio files.
        
        Args:
            audio_paths: List of audio file paths
            model_name: Name of the model to use
        
        Returns:
            List of prediction results
        """
        results = []
        
        logger.info(f"Processing {len(audio_paths)} audio files")
        
        for audio_path in audio_paths:
            try:
                result = self.predict_single_file(audio_path, model_name)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {audio_path}: {e}")
                results.append({
                    'file_path': audio_path,
                    'error': str(e),
                    'model': model_name
                })
        
        return results
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available models.
        
        Returns:
            List of model names
        """
        return list(self.models.keys())
    
    def get_model_info(self) -> Dict:
        """
        Get information about loaded models.
        
        Returns:
            Dictionary with model information
        """
        return {
            'available_models': self.get_available_models(),
            'classes': self.label_encoder.classes_.tolist() if self.label_encoder else [],
            'feature_count': self.feature_metadata['feature_count'] if self.feature_metadata else 0,
            'num_classes': self.feature_metadata['num_classes'] if self.feature_metadata else 0
        }
    
    def validate_audio_file(self, audio_path: str) -> Dict:
        """
        Validate an audio file and return basic information.
        
        Args:
            audio_path: Path to the audio file
        
        Returns:
            Dictionary with validation results
        """
        if not os.path.exists(audio_path):
            return {
                'valid': False,
                'error': 'File not found',
                'file_path': audio_path
            }
        
        try:
            # Load audio
            signal, sr = librosa.load(audio_path, sr=None, mono=True)
            
            # Extract basic features
            features = extract_features(signal, sr)
            
            validation_result = {
                'valid': True,
                'file_path': audio_path,
                'duration': len(signal) / sr,
                'sample_rate': sr,
                'signal_length': len(signal),
                'feature_count': len(features),
                'feature_shape': features.shape,
                'features_exist': not np.isnan(features).any() and not np.isinf(features).any()
            }
            
            return validation_result
            
        except Exception as e:
            return {
                'valid': False,
                'error': str(e),
                'file_path': audio_path
            }