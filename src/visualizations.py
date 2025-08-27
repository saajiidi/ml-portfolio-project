"""
Visualization utilities for ML portfolio project.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report
import plotly.express as px
import plotly.graph_objects as go

class MLVisualizer:
    """Creates visualizations for ML analysis."""
    
    def __init__(self):
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_feature_importance(self, model, feature_names, top_n=10):
        """Plot feature importance for tree-based models."""
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:top_n]
            
            plt.figure(figsize=(10, 6))
            plt.title(f'Top {top_n} Feature Importances')
            plt.bar(range(top_n), importances[indices])
            plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45)
            plt.tight_layout()
            return plt.gcf()
        return None
    
    def plot_confusion_matrix(self, y_true, y_pred, class_names=None):
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        return plt.gcf()
    
    def plot_model_comparison(self, results, metric='accuracy'):
        """Compare model performance."""
        models = list(results.keys())
        scores = [results[model].get(metric, 0) for model in models]
        
        plt.figure(figsize=(12, 6))
        bars = plt.bar(models, scores)
        plt.title(f'Model Comparison - {metric.title()}')
        plt.xticks(rotation=45)
        plt.ylabel(metric.title())
        
        # Add value labels on bars
        for bar, score in zip(bars, scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        return plt.gcf()
    
    def plot_data_distribution(self, X, y):
        """Plot data distribution and correlations."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Feature correlations
        corr = X.corr()
        sns.heatmap(corr, ax=axes[0,0], cmap='coolwarm', center=0)
        axes[0,0].set_title('Feature Correlations')
        
        # Target distribution
        if len(np.unique(y)) < 20:  # Classification
            y.value_counts().plot(kind='bar', ax=axes[0,1])
            axes[0,1].set_title('Class Distribution')
        else:  # Regression
            axes[0,1].hist(y, bins=30, alpha=0.7)
            axes[0,1].set_title('Target Distribution')
        
        # Feature distributions (first few features)
        for i, col in enumerate(X.columns[:2]):
            ax = axes[1, i]
            ax.hist(X[col], bins=30, alpha=0.7)
            ax.set_title(f'{col} Distribution')
        
        plt.tight_layout()
        return fig
