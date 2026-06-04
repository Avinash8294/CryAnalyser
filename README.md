# Cry Analysis API

A production-ready FastAPI application for infant cry analysis and classification. This application converts audio recordings into meaningful predictions using machine learning models.

## Features

- **Multi-Model Support**: Random Forest, XGBoost, Deep Neural Network, and Stacking Ensemble
- **Audio Feature Extraction**: Comprehensive audio features including MFCCs, spectral features, and temporal characteristics
- **Data Augmentation**: Automatic audio augmentation for better model generalization
- **FastAPI REST API**: Production-ready REST API with comprehensive endpoints
- **Render Deployment**: Ready for deployment on Render.com
- **Error Handling**: Robust error handling and validation
- **Logging**: Comprehensive logging for monitoring and debugging

## Project Structure

```
CryAnalyser/
├── app.py                 # FastAPI application
├── training.py            # Training module with all ML models
├── prediction.py         # Prediction module
├── feature_extraction.py  # Audio feature extraction
├── models/               # Directory for trained models
├── requirements.txt      # Python dependencies
├── render.yaml          # Render deployment configuration
├── .gitignore           # Git ignore file
└── README.md            # This file
```

## Installation

### Local Development

1. Clone the repository:
```bash
git clone <repository-url>
cd CryAnalyser
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables (optional):
```bash
export DATASET_PATH="./kaggle_dataset/extracted"
```

### Deploy to Render

1. Create a new Web Service on Render.com
2. Connect your GitHub repository
3. Configure the service settings:
   - Name: cry-analysis-api
   - Runtime: Python 3.11
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Set environment variables:
   - `PORT`: 10000 (or leave empty for auto-assignment)
   - `DATASET_PATH`: Path to your dataset (optional if using pre-trained models)

## Dataset Structure

The application expects a dataset directory with the following structure:

```
dataset/
├── label1/
│   ├── audio1.wav
│   ├── audio2.wav
│   └── ...
├── label2/
│   ├── audio3.wav
│   ├── audio4.wav
│   └── ...
└── ...
```

Where each subdirectory represents a different cry type/label.

## API Endpoints

### Health Check
- **GET** `/health`
  - Check API health and model availability
  - Returns status and available models

### Training
- **POST** `/train`
  - Start training the models
  - Query parameter: `dataset_path` (optional, uses env variable if not provided)
  - Returns training status and results

### Prediction
- **POST** `/predict`
  - Predict cry type for a single audio file
  - File upload: WAV format
  - Query parameter: `model_name` (default: "stacking")
  - Returns prediction with confidence scores

- **POST** `/predict/batch`
  - Predict cry types for multiple audio files
  - File upload: Multiple WAV files
  - Query parameter: `model_name` (default: "stacking")
  - Returns list of predictions

### Model Information
- **GET** `/models`
  - Get information about available models
  - Returns model details and configuration

### Training Status
- **GET** `/training/status`
  - Get current training status
  - Returns training progress and results

## Usage Examples

### 1. Check API Health
```bash
curl http://localhost:8000/health
```

### 2. Start Training
```bash
curl -X POST "http://localhost:8000/train?dataset_path=./my_dataset"
```

### 3. Single File Prediction
```bash
curl -X POST "http://localhost:8000/predict?model_name=stacking" \
  -F "file=@audio.wav"
```

### 4. Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict/batch?model_name=xgboost" \
  -F "file=@audio1.wav" \
  -F "file=@audio2.wav" \
  -F "file=@audio3.wav"
```

### 5. Get Model Information
```bash
curl http://localhost:8000/models
```

## Models

### Available Models

1. **Random Forest**
   - Ensemble of decision trees
   - Good for baseline performance
   - Fast inference

2. **XGBoost**
   - Gradient boosting algorithm
   - High accuracy
   - Handles imbalanced data well

3. **Deep Neural Network (DNN)**
   - Multi-layer neural network
   - Learns complex patterns
   - Requires more computational resources

4. **Stacking Ensemble**
   - Combines multiple models
   - Typically achieves the best performance
   - Slower inference but highest accuracy

### Model Selection

- **For accuracy**: Use the stacking ensemble (default)
- **For speed**: Use Random Forest or XGBoost
- **For complex patterns**: Use the DNN

## Audio Processing

### Feature Extraction

The application extracts comprehensive audio features:

- **MFCCs**: 40 coefficients + their deltas and delta-deltas
- **Spectral Features**: Centroid, bandwidth, rolloff, contrast
- **Temporal Features**: RMS energy, zero crossing rate
- **Frequency Domain**: Mel-spectrogram, chroma features
- **Harmonic Features**: Tonnetz features

### Data Augmentation

The training process includes:
- Time stretching (±10%)
- Pitch shifting (±2 semitones)
- Gaussian noise addition

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `PORT` | API port number | 8000 |
| `DATASET_PATH` | Path to dataset directory | "./kaggle_dataset/extracted" |

## Monitoring and Logging

The application includes comprehensive logging:

- Training progress logs
- Prediction logs
- Error logging
- Performance metrics

Logs can be accessed through:
- Console output (local development)
- Render logs (production deployment)

## Error Handling

The API includes robust error handling:

- File validation (WAV format, size limits)
- Model availability checks
- Dataset validation
- Graceful error responses
- Detailed error messages

## Performance Considerations

- **Training**: Can take several minutes depending on dataset size
- **Inference**: Fast for single files (seconds)
- **Memory Usage**: Models are loaded into memory at startup
- **Scalability**: Single-instance deployment on Render

## Deployment Notes

### Render-Specific Considerations

1. **Model Persistence**: Trained models are stored in the container
2. **Dataset Upload**: Upload datasets via Render dashboard or use external storage
3. **Resource Limits**: Adjust CPU/memory based on your needs
4. **Health Checks**: Configure appropriate health check intervals

### Production Recommendations

1. **Use External Storage**: Store large datasets and models on cloud storage
2. **Load Balancing**: Deploy multiple instances for high availability
3. **Caching**: Implement model caching for better performance
4. **Monitoring**: Set up logging and monitoring services
5. **Security**: Add authentication and rate limiting

## Troubleshooting

### Common Issues

1. **Dataset Not Found**: Ensure the dataset path is correct and accessible
2. **Model Loading Errors**: Check all dependencies are installed
3. **Memory Issues**: Reduce dataset size or increase memory allocation
4. **Port Conflicts**: Ensure the specified port is available

### Debug Mode

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review the logs for error messages
3. Create an issue on GitHub with detailed information

---

**Note**: This application is designed for research and educational purposes. Ensure proper validation and testing before deploying to production environments.