import os
import numpy as np
import pandas as pd
import logging
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks

from feature_extraction import build_feature_dataset

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class CryAnalysisTrainer:
    def __init__(self, dataset_path: str, models_dir: str = "models"):
        """
        Initialize the trainer with dataset path and models directory.
        
        Args:
            dataset_path: Path to the dataset directory
            models_dir: Directory to save trained models
        """
        self.dataset_path = dataset_path
        self.models_dir = models_dir
        self.models = {}
        self.scaler = None
        self.label_encoder = None
        self.feature_metadata = None
        
        # Create models directory if it doesn't exist
        os.makedirs(models_dir, exist_ok=True)
    
    def load_dataset(self) -> tuple:
        """
        Load and prepare the dataset.
        
        Returns:
            Tuple of (X, y, label_encoder)
        """
        logger.info("Loading dataset...")
        
        # Check if dataset exists
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"Dataset not found at: {self.dataset_path}")
        
        # Load dataset
        try:
            audio_dataset = {
                'audio_link': [],
                'label': []
            }
            
            # Traverse directories to find .wav files and extract labels
            for root, dirs, files in os.walk(self.dataset_path):
                for file in files:
                    if file.endswith('.wav'):
                        full_path = os.path.join(root, file)
                        # The label is the name of the immediate parent directory
                        label = os.path.basename(root)
                        audio_dataset['audio_link'].append(full_path)
                        audio_dataset['label'].append(label)
            
            if len(audio_dataset['audio_link']) == 0:
                raise ValueError(f"No .wav files found in dataset path: {self.dataset_path}")
            
            # Create DataFrame
            df = pd.DataFrame(audio_dataset)
            logger.info(f"Loaded {len(df)} audio files with {len(set(df['label']))} unique labels")
            logger.info(f"Class distribution: {df['label'].value_counts().to_dict()}")
            
            # Build feature dataset
            X_raw, y_raw = build_feature_dataset(df, augment=True)
            
            # Encode labels
            self.label_encoder = LabelEncoder()
            y_encoded = self.label_encoder.fit_transform(y_raw)
            
            # Store feature metadata
            self.feature_metadata = {
                'feature_count': X_raw.shape[1],
                'classes': self.label_encoder.classes_.tolist(),
                'num_classes': len(self.label_encoder.classes_),
                'dataset_size': len(X_raw)
            }
            
            logger.info(f"Features shape: {X_raw.shape}")
            logger.info(f"Classes: {self.label_encoder.classes_}")
            
            return X_raw, y_encoded
            
        except Exception as e:
            logger.error(f"Error loading dataset: {e}")
            raise
    
    def prepare_data(self, X: np.ndarray, y: np.ndarray, test_size: float = 0.2, random_state: int = 42) -> tuple:
        """
        Prepare data for training by splitting and scaling.
        
        Args:
            X: Feature matrix
            y: Encoded labels
            test_size: Proportion of data for testing
            random_state: Random seed
        
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("Preparing data for training...")
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Scale features
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Apply SMOTE for class balancing (only on training set)
        smote = SMOTE(random_state=random_state)
        X_train_balanced, y_train_balanced = smote.fit_resample(X_train_scaled, y_train)
        
        logger.info(f"Training set size after SMOTE: {X_train_balanced.shape[0]}")
        logger.info(f"Test set size: {X_test_scaled.shape[0]}")
        logger.info(f"Feature count: {X_train_balanced.shape[1]}")
        
        return X_train_balanced, X_test_scaled, y_train_balanced, y_test
    
    def train_random_forest(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> tuple:
        """
        Train Random Forest model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Tuple of (model, accuracy)
        """
        logger.info("Training Random Forest model...")
        
        rf_model = RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            class_weight='balanced',
            n_jobs=-1,
            random_state=42
        )
        
        rf_model.fit(X_train, y_train)
        rf_preds = rf_model.predict(X_test)
        rf_acc = accuracy_score(y_test, rf_preds)
        
        logger.info(f"Random Forest Accuracy: {rf_acc:.4f}")
        
        return rf_model, rf_acc
    
    def train_xgboost(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> tuple:
        """
        Train XGBoost model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Tuple of (model, accuracy)
        """
        logger.info("Training XGBoost model...")
        
        xgb_model = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=1,
            gamma=0.1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            use_label_encoder=False,
            eval_metric='mlogloss',
            n_jobs=-1,
            random_state=42
        )
        
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_test, y_test)],
            early_stopping_rounds=30,
            verbose=False
        )
        
        xgb_preds = xgb_model.predict(X_test)
        xgb_acc = accuracy_score(y_test, xgb_preds)
        
        logger.info(f"XGBoost Accuracy: {xgb_acc:.4f}")
        
        return xgb_model, xgb_acc
    
    def train_dnn(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray, num_classes: int) -> tuple:
        """
        Train Deep Neural Network model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
            num_classes: Number of output classes
        
        Returns:
            Tuple of (model, accuracy)
        """
        logger.info("Training Deep Neural Network...")
        
        def build_dnn(input_dim, num_classes):
            inputs = keras.Input(shape=(input_dim,))
            
            x = layers.Dense(512, kernel_regularizer=regularizers.l2(1e-4))(inputs)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
            x = layers.Dropout(0.4)(x)
            
            x = layers.Dense(256, kernel_regularizer=regularizers.l2(1e-4))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
            x = layers.Dropout(0.3)(x)
            
            x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation('relu')(x)
            x = layers.Dropout(0.3)(x)
            
            x = layers.Dense(64, activation='relu')(x)
            x = layers.Dropout(0.2)(x)
            
            outputs = layers.Dense(num_classes, activation='softmax')(x)
            
            model = keras.Model(inputs, outputs)
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=1e-3),
                loss='sparse_categorical_crossentropy',
                metrics=['accuracy']
            )
            return model
        
        dnn_model = build_dnn(X_train.shape[1], num_classes)
        
        # Callbacks
        cb_list = [
            callbacks.EarlyStopping(monitor='val_accuracy', patience=15, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6)
        ]
        
        history = dnn_model.fit(
            X_train, y_train,
            epochs=150,
            batch_size=32,
            validation_data=(X_test, y_test),
            callbacks=cb_list,
            verbose=1
        )
        
        _, dnn_acc = dnn_model.evaluate(X_test, y_test, verbose=0)
        
        logger.info(f"DNN Accuracy: {dnn_acc:.4f}")
        
        return dnn_model, dnn_acc
    
    def train_stacking_ensemble(self, X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> tuple:
        """
        Train Stacking ensemble model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_test: Test features
            y_test: Test labels
        
        Returns:
            Tuple of (model, accuracy)
        """
        logger.info("Training Stacking Ensemble model...")
        
        estimators = [
            ('rf', RandomForestClassifier(
                n_estimators=300, max_features='sqrt',
                class_weight='balanced', n_jobs=-1, random_state=42
            )),
            ('xgb', XGBClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=6,
                use_label_encoder=False, eval_metric='mlogloss',
                n_jobs=-1, random_state=42
            ))
        ]
        
        stacking_model = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000, C=1.0),
            cv=5,
            n_jobs=-1
        )
        
        stacking_model.fit(X_train, y_train)
        stack_preds = stacking_model.predict(X_test)
        stack_acc = accuracy_score(y_test, stack_preds)
        
        logger.info(f"Stacking Ensemble Accuracy: {stack_acc:.4f}")
        
        return stacking_model, stack_acc
    
    def train_all_models(self, test_size: float = 0.2, random_state: int = 42) -> dict:
        """
        Train all models and return results.
        
        Args:
            test_size: Proportion of data for testing
            random_state: Random seed
        
        Returns:
            Dictionary containing all trained models and results
        """
        logger.info("Starting training process...")
        
        # Load and prepare data
        X, y = self.load_dataset()
        X_train, X_test, y_train, y_test = self.prepare_data(X, y, test_size, random_state)
        
        results = {}
        
        # Train individual models
        rf_model, rf_acc = self.train_random_forest(X_train, y_train, X_test, y_test)
        xgb_model, xgb_acc = self.train_xgboost(X_train, y_train, X_test, y_test)
        dnn_model, dnn_acc = self.train_dnn(X_train, y_train, X_test, y_test, self.feature_metadata['num_classes'])
        stacking_model, stack_acc = self.train_stacking_ensemble(X_train, y_train, X_test, y_test)
        
        # Store models
        self.models['random_forest'] = rf_model
        self.models['xgboost'] = xgb_model
        self.models['dnn'] = dnn_model
        self.models['stacking'] = stacking_model
        
        # Store results
        results = {
            'Random Forest': rf_acc,
            'XGBoost': xgb_acc,
            'Deep Neural Net': dnn_acc,
            'Stacking Ensemble': stack_acc
        }
        
        # Find best model
        best_model_name = max(results, key=results.get)
        results['best_model'] = best_model_name
        
        logger.info("=" * 45)
        logger.info(f"{'MODEL':<25} {'ACCURACY':>10}")
        logger.info("=" * 45)
        for name, acc in sorted(results.items(), key=lambda x: -x[1]) if isinstance(name, str) else results.items():
            if isinstance(name, str):
                bar = '█' * int(acc * 30)
                logger.info(f"{name:<25} {acc:>9.4f}  {bar}")
        logger.info("=" * 45)
        logger.info(f"Best model: {best_model_name} ({results[best_model_name]:.4f})")
        
        return results
    
    def save_models(self):
        """
        Save all trained models and artifacts.
        """
        import pickle
        
        logger.info("Saving models and artifacts...")
        
        # Save traditional ML models and artifacts
        ml_artifacts = {
            'stacking_model': self.models.get('stacking'),
            'random_forest': self.models.get('random_forest'),
            'xgboost': self.models.get('xgboost'),
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_metadata': self.feature_metadata
        }
        
        with open(os.path.join(self.models_dir, 'cry_analysis_artifacts.pkl'), 'wb') as f:
            pickle.dump(ml_artifacts, f)
        
        # Save DNN model
        if 'dnn' in self.models:
            self.models['dnn'].save(os.path.join(self.models_dir, 'cry_analysis_dnn.keras'))
        
        logger.info("Models saved successfully:")
        logger.info("  cry_analysis_artifacts.pkl  — stacking + RF + XGB + scaler + label encoder")
        logger.info("  cry_analysis_dnn.keras       — DNN model")
        
        return {
            'ml_artifacts_path': os.path.join(self.models_dir, 'cry_analysis_artifacts.pkl'),
            'dnn_model_path': os.path.join(self.models_dir, 'cry_analysis_dnn.keras')
        }