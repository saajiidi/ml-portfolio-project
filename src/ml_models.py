"""
Machine Learning models implementation for portfolio project.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import silhouette_score, adjusted_rand_score
import joblib
import os

class MLModelManager:
    """Manages multiple ML models for classification, regression, and clustering."""
    
    def __init__(self, models_dir='../models'):
        self.models_dir = models_dir
        self.classification_models = {}
        self.regression_models = {}
        self.clustering_models = {}
        self.trained_models = {}
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all model types."""
        # Classification models
        self.classification_models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000),
            'svm': SVC(random_state=42, probability=True),
            'knn': KNeighborsClassifier(n_neighbors=5),
            'decision_tree': DecisionTreeClassifier(random_state=42),
            'naive_bayes': GaussianNB(),
            'gradient_boosting': GradientBoostingClassifier(random_state=42)
        }
        
        # Regression models
        self.regression_models = {
            'random_forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'linear_regression': LinearRegression(),
            'ridge': Ridge(random_state=42),
            'lasso': Lasso(random_state=42),
            'svm': SVR(),
            'knn': KNeighborsRegressor(n_neighbors=5),
            'decision_tree': DecisionTreeRegressor(random_state=42),
            'gradient_boosting': GradientBoostingRegressor(random_state=42)
        }
        
        # Clustering models
        self.clustering_models = {
            'kmeans': KMeans(n_clusters=3, random_state=42),
            'dbscan': DBSCAN(eps=0.5, min_samples=5),
            'agglomerative': AgglomerativeClustering(n_clusters=3)
        }
    
    def train_classification_models(self, X_train, y_train):
        """Train all classification models."""
        results = {}
        
        for name, model in self.classification_models.items():
            try:
                model.fit(X_train, y_train)
                self.trained_models[f'classification_{name}'] = model
                results[name] = {'status': 'success', 'model': model}
            except Exception as e:
                results[name] = {'status': 'error', 'error': str(e)}
        
        return results
    
    def train_regression_models(self, X_train, y_train):
        """Train all regression models."""
        results = {}
        
        for name, model in self.regression_models.items():
            try:
                model.fit(X_train, y_train)
                self.trained_models[f'regression_{name}'] = model
                results[name] = {'status': 'success', 'model': model}
            except Exception as e:
                results[name] = {'status': 'error', 'error': str(e)}
        
        return results
    
    def train_clustering_models(self, X):
        """Train all clustering models."""
        results = {}
        
        for name, model in self.clustering_models.items():
            try:
                labels = model.fit_predict(X)
                self.trained_models[f'clustering_{name}'] = model
                results[name] = {'status': 'success', 'model': model, 'labels': labels}
            except Exception as e:
                results[name] = {'status': 'error', 'error': str(e)}
        
        return results
    
    def evaluate_classification_models(self, X_test, y_test):
        """Evaluate all trained classification models."""
        results = {}
        
        for model_key, model in self.trained_models.items():
            if not model_key.startswith('classification_'):
                continue
                
            name = model_key.replace('classification_', '')
            try:
                y_pred = model.predict(X_test)
                y_pred_proba = model.predict_proba(X_test) if hasattr(model, 'predict_proba') else None
                
                metrics = {
                    'accuracy': accuracy_score(y_test, y_pred),
                    'precision': precision_score(y_test, y_pred, average='weighted'),
                    'recall': recall_score(y_test, y_pred, average='weighted'),
                    'f1_score': f1_score(y_test, y_pred, average='weighted')
                }
                
                # Add ROC AUC for binary classification
                if len(np.unique(y_test)) == 2 and y_pred_proba is not None:
                    metrics['roc_auc'] = roc_auc_score(y_test, y_pred_proba[:, 1])
                
                results[name] = metrics
            except Exception as e:
                results[name] = {'error': str(e)}
        
        return results
    
    def evaluate_regression_models(self, X_test, y_test):
        """Evaluate all trained regression models."""
        results = {}
        
        for model_key, model in self.trained_models.items():
            if not model_key.startswith('regression_'):
                continue
                
            name = model_key.replace('regression_', '')
            try:
                y_pred = model.predict(X_test)
                
                metrics = {
                    'mse': mean_squared_error(y_test, y_pred),
                    'mae': mean_absolute_error(y_test, y_pred),
                    'r2_score': r2_score(y_test, y_pred),
                    'rmse': np.sqrt(mean_squared_error(y_test, y_pred))
                }
                
                results[name] = metrics
            except Exception as e:
                results[name] = {'error': str(e)}
        
        return results
    
    def evaluate_clustering_models(self, X, true_labels=None):
        """Evaluate all trained clustering models."""
        results = {}
        
        for model_key, model in self.trained_models.items():
            if not model_key.startswith('clustering_'):
                continue
                
            name = model_key.replace('clustering_', '')
            try:
                labels = model.labels_ if hasattr(model, 'labels_') else model.fit_predict(X)
                
                metrics = {
                    'silhouette_score': silhouette_score(X, labels) if len(np.unique(labels)) > 1 else -1,
                    'n_clusters': len(np.unique(labels))
                }
                
                if true_labels is not None:
                    metrics['adjusted_rand_score'] = adjusted_rand_score(true_labels, labels)
                
                results[name] = metrics
            except Exception as e:
                results[name] = {'error': str(e)}
        
        return results
    
    def get_best_model(self, results, metric='accuracy'):
        """Get the best performing model based on a specific metric."""
        if not results:
            return None
        
        valid_results = {k: v for k, v in results.items() if 'error' not in v}
        if not valid_results:
            return None
        
        if metric in ['mse', 'mae', 'rmse']:  # Lower is better
            best_model = min(valid_results.items(), key=lambda x: x[1][metric])
        else:  # Higher is better
            best_model = max(valid_results.items(), key=lambda x: x[1][metric])
        
        return best_model
    
    def save_model(self, model_name, model, filepath=None):
        """Save a trained model to disk."""
        if filepath is None:
            os.makedirs(self.models_dir, exist_ok=True)
            filepath = os.path.join(self.models_dir, f'{model_name}.joblib')
        
        joblib.dump(model, filepath)
        return filepath
    
    def load_model(self, filepath):
        """Load a saved model from disk."""
        return joblib.load(filepath)
