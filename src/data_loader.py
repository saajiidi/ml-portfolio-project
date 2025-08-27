"""
Data loading and preprocessing utilities for ML portfolio project.
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, fetch_california_housing, make_classification, make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

class DataLoader:
    """Handles loading and preprocessing of various datasets."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
    
    def load_iris_dataset(self):
        """Load and prepare the Iris dataset for classification."""
        iris = load_iris()
        X = pd.DataFrame(iris.data, columns=iris.feature_names)
        y = pd.Series(iris.target, name='species')
        
        return X, y, iris.target_names
    
    def load_housing_dataset(self):
        """Load and prepare the California Housing dataset for regression."""
        try:
            housing = fetch_california_housing()
            X = pd.DataFrame(housing.data, columns=housing.feature_names)
            y = pd.Series(housing.target, name='price')
            return X, y, housing.feature_names
        except ImportError:
            # Fallback to synthetic data if housing dataset is unavailable
            X, y = make_regression(n_samples=506, n_features=8, noise=0.1, random_state=42)
            feature_names = [f'feature_{i}' for i in range(8)]
            X = pd.DataFrame(X, columns=feature_names)
            y = pd.Series(y, name='price')
            return X, y, feature_names
    
    def create_synthetic_classification_data(self, n_samples=1000, n_features=10):
        """Create synthetic classification dataset."""
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_features//2,
            n_redundant=2,
            n_clusters_per_class=1,
            random_state=42
        )
        
        feature_names = [f'feature_{i}' for i in range(n_features)]
        X = pd.DataFrame(X, columns=feature_names)
        y = pd.Series(y, name='target')
        
        return X, y
    
    def preprocess_data(self, X, y, test_size=0.2, scale_features=True):
        """Split and preprocess the data."""
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y if len(np.unique(y)) < 20 else None
        )
        
        if scale_features:
            X_train_scaled = pd.DataFrame(
                self.scaler.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            return X_train_scaled, X_test_scaled, y_train, y_test
        
        return X_train, X_test, y_train, y_test
    
    def get_dataset_info(self, X, y):
        """Get basic information about the dataset."""
        info = {
            'n_samples': len(X),
            'n_features': len(X.columns),
            'feature_names': list(X.columns),
            'target_name': y.name,
            'missing_values': X.isnull().sum().sum(),
            'data_types': X.dtypes.to_dict()
        }
        
        if len(np.unique(y)) < 20:  # Classification
            info['task_type'] = 'classification'
            info['n_classes'] = len(np.unique(y))
            info['class_distribution'] = y.value_counts().to_dict()
        else:  # Regression
            info['task_type'] = 'regression'
            info['target_stats'] = {
                'mean': float(y.mean()),
                'std': float(y.std()),
                'min': float(y.min()),
                'max': float(y.max())
            }
        
        return info
