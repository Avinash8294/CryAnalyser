import os
import librosa
import numpy as np
import logging
from typing import List, Tuple, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def extract_features(y: np.ndarray, sr: int, n_mfcc: int = 40) -> np.ndarray:
    """
    Extracts a rich set of audio features from a signal array.
    Returns a 1D numpy array.
    """
    features = []
    
    # MFCCs: mean and std across time
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))
    
    # MFCC deltas (velocity)
    mfcc_delta = librosa.feature.delta(mfcc)
    features.extend(np.mean(mfcc_delta, axis=1))
    features.extend(np.std(mfcc_delta, axis=1))
    
    # MFCC delta-deltas (acceleration)
    mfcc_delta2 = librosa.feature.delta(mfcc, order=2)
    features.extend(np.mean(mfcc_delta2, axis=1))
    features.extend(np.std(mfcc_delta2, axis=1))
    
    # Mel-spectrogram band statistics
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=32)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    features.extend(np.mean(mel_db, axis=1))
    features.extend(np.std(mel_db, axis=1))
    
    # RMS Energy
    rms = librosa.feature.rms(y=y)
    features.append(np.mean(rms))
    features.append(np.std(rms))
    
    # Spectral Centroid
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append(np.mean(centroid))
    features.append(np.std(centroid))
    
    # Spectral Bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    features.append(np.mean(bandwidth))
    features.append(np.std(bandwidth))
    
    # Spectral Rolloff
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features.append(np.mean(rolloff))
    features.append(np.std(rolloff))
    
    # Spectral Contrast
    fmin_sc = 200.0
    safe_bands = max(1, min(6, int(np.floor(np.log2((sr / 2) / fmin_sc)))))
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr, fmin=fmin_sc, n_bands=safe_bands)
    # Pad to 7 rows so feature vector length stays constant across all sample rates
    pad = np.zeros((7 - contrast.shape[0], contrast.shape[1]))
    contrast = np.vstack([contrast, pad])
    features.extend(np.mean(contrast, axis=1))
    features.extend(np.std(contrast, axis=1))
    
    # Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append(np.mean(zcr))
    features.append(np.std(zcr))
    
    # Chroma STFT
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features.extend(np.mean(chroma, axis=1))
    features.extend(np.std(chroma, axis=1))
    
    # Tonnetz (tonal centroid features)
    harmonic = librosa.effects.harmonic(y)
    tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)
    features.extend(np.mean(tonnetz, axis=1))
    features.extend(np.std(tonnetz, axis=1))
    
    return np.array(features, dtype=np.float32)

def augment_audio(y: np.ndarray, sr: int) -> List[np.ndarray]:
    """
    Returns a list of augmented signal variants for a given audio clip.
    """
    augmented = []
    
    # Time stretch: slightly faster and slower
    augmented.append(librosa.effects.time_stretch(y, rate=1.1))
    augmented.append(librosa.effects.time_stretch(y, rate=0.9))
    
    # Pitch shift: up and down by 2 semitones
    augmented.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=2))
    augmented.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=-2))
    
    # Additive Gaussian noise
    noise = np.random.normal(0, 0.005, y.shape)
    augmented.append(y + noise)
    
    return augmented

def build_feature_dataset(audio_dataframe: dict, augment: bool = True, sr: int = 22050) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build feature dataset from audio DataFrame.
    
    Args:
        audio_dataframe: Dictionary with 'audio_link' and 'label' keys
        augment: Whether to apply data augmentation
        sr: Sample rate for audio loading
    
    Returns:
        Tuple of (features, labels)
    """
    X, y = [], []
    failed = []
    total = len(audio_dataframe)
    
    logger.info(f"Starting feature extraction for {total} audio files")
    
    for i, row in audio_dataframe.iterrows():
        audio_path = row['audio_link']
        label = row['label']
        
        if not os.path.exists(audio_path):
            failed.append((audio_path, 'file not found'))
            continue
        
        try:
            signal, _ = librosa.load(audio_path, sr=sr, mono=True)
            
            if len(signal) == 0:
                failed.append((audio_path, 'empty signal'))
                continue
            
            feat = extract_features(signal, sr)
            X.append(feat)
            y.append(label)
            
            if augment:
                for aug_signal in augment_audio(signal, sr):
                    X.append(extract_features(aug_signal, sr))
                    y.append(label)
            
            if (i + 1) % 50 == 0:
                logger.info(f"  {i + 1}/{total} files processed — {len(X)} feature vectors so far")
        
        except Exception as e:
            failed.append((audio_path, str(e)))
    
    if failed:
        logger.warning(f"{len(failed)} files skipped:")
        for path_failed, reason in failed[:10]:
            logger.warning(f"  {os.path.basename(path_failed)}: {reason}")
        if len(failed) > 10:
            logger.warning(f"  ... and {len(failed) - 10} more")
    
    if len(X) == 0:
        raise RuntimeError("Feature extraction produced zero samples. All files failed.")
    
    logger.info(f"Feature extraction completed. Features shape: {np.array(X).shape}, Labels shape: {np.array(y).shape}")
    
    return np.array(X, dtype=np.float32), np.array(y)

def load_audio_dataset(dataset_path: str) -> dict:
    """
    Load audio dataset from a directory structure.
    
    Args:
        dataset_path: Path to dataset directory containing labeled subdirectories
    
    Returns:
        Dictionary with 'audio_link' and 'label' keys
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
    
    audio_links = []
    labels = []
    
    logger.info(f"Loading audio dataset from: {dataset_path}")
    
    # Traverse directories to find .wav files and extract labels
    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith('.wav'):
                full_path = os.path.join(root, file)
                # The label is the name of the immediate parent directory
                label = os.path.basename(root)
                audio_links.append(full_path)
                labels.append(label)
    
    if len(audio_links) == 0:
        raise ValueError(f"No .wav files found in dataset path: {dataset_path}")
    
    dataset = {
        'audio_link': audio_links,
        'label': labels
    }
    
    logger.info(f"Loaded {len(audio_links)} audio files with {len(set(labels))} unique labels")
    
    return dataset