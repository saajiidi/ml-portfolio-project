"""
Main script to run the ML portfolio project.
Demonstrates classification, regression, and clustering on different datasets.
"""

import sys
import os
sys.path.append('src')

from data_loader import DataLoader
from ml_models import MLModelManager
from visualizations import MLVisualizer
import pandas as pd
import matplotlib.pyplot as plt

def main():
    """Main function to run the ML portfolio project."""
    print("Starting ML Portfolio Project")
    print("=" * 50)
    
    # Initialize components
    data_loader = DataLoader()
    model_manager = MLModelManager()
    visualizer = MLVisualizer()
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # 1. CLASSIFICATION TASK - Iris Dataset
    print("\nCLASSIFICATION TASK - Iris Dataset")
    print("-" * 40)
    
    X_iris, y_iris, class_names = data_loader.load_iris_dataset()
    print(f"Dataset shape: {X_iris.shape}")
    print(f"Classes: {class_names}")
    
    # Get dataset info
    iris_info = data_loader.get_dataset_info(X_iris, y_iris)
    print(f"Task type: {iris_info['task_type']}")
    print(f"Number of classes: {iris_info['n_classes']}")
    
    # Preprocess data
    X_train_iris, X_test_iris, y_train_iris, y_test_iris = data_loader.preprocess_data(X_iris, y_iris)
    
    # Train classification models
    print("\nTraining classification models...")
    classification_results = model_manager.train_classification_models(X_train_iris, y_train_iris)
    
    # Evaluate models
    classification_metrics = model_manager.evaluate_classification_models(X_test_iris, y_test_iris)
    
    print("\nClassification Results:")
    for model, metrics in classification_metrics.items():
        if 'error' not in metrics:
            print(f"{model:20} | Accuracy: {metrics['accuracy']:.3f} | F1: {metrics['f1_score']:.3f}")
    
    # Get best classification model
    best_clf = model_manager.get_best_model(classification_metrics, 'accuracy')
    if best_clf:
        print(f"\nBest Classification Model: {best_clf[0]} (Accuracy: {best_clf[1]['accuracy']:.3f})")
    
    # 2. REGRESSION TASK - Housing Dataset
    print("\nREGRESSION TASK - Housing Dataset")
    print("-" * 40)
    
    X_housing, y_housing, feature_names = data_loader.load_housing_dataset()
    print(f"Dataset shape: {X_housing.shape}")
    
    # Get dataset info
    housing_info = data_loader.get_dataset_info(X_housing, y_housing)
    print(f"Task type: {housing_info['task_type']}")
    
    # Preprocess data
    X_train_housing, X_test_housing, y_train_housing, y_test_housing = data_loader.preprocess_data(
        X_housing, y_housing, scale_features=True
    )
    
    # Train regression models
    print("\nTraining regression models...")
    regression_results = model_manager.train_regression_models(X_train_housing, y_train_housing)
    
    # Evaluate models
    regression_metrics = model_manager.evaluate_regression_models(X_test_housing, y_test_housing)
    
    print("\nRegression Results:")
    for model, metrics in regression_metrics.items():
        if 'error' not in metrics:
            print(f"{model:20} | R²: {metrics['r2_score']:.3f} | RMSE: {metrics['rmse']:.3f}")
    
    # Get best regression model
    best_reg = model_manager.get_best_model(regression_metrics, 'r2_score')
    if best_reg:
        print(f"\nBest Regression Model: {best_reg[0]} (R²: {best_reg[1]['r2_score']:.3f})")
    
    # 3. CLUSTERING TASK - Synthetic Data
    print("\nCLUSTERING TASK - Synthetic Data")
    print("-" * 40)
    
    X_cluster, y_cluster = data_loader.create_synthetic_classification_data(n_samples=300, n_features=4)
    print(f"Dataset shape: {X_cluster.shape}")
    
    # Scale data for clustering
    X_cluster_scaled = pd.DataFrame(
        data_loader.scaler.fit_transform(X_cluster),
        columns=X_cluster.columns
    )
    
    # Train clustering models
    print("\nTraining clustering models...")
    clustering_results = model_manager.train_clustering_models(X_cluster_scaled)
    
    # Evaluate clustering
    clustering_metrics = model_manager.evaluate_clustering_models(X_cluster_scaled, y_cluster)
    
    print("\nClustering Results:")
    for model, metrics in clustering_metrics.items():
        if 'error' not in metrics:
            print(f"{model:20} | Silhouette: {metrics['silhouette_score']:.3f} | Clusters: {metrics['n_clusters']}")
    
    # 4. CREATE VISUALIZATIONS
    print("\nCreating Visualizations...")
    print("-" * 40)
    
    # Model comparison plots
    if classification_metrics:
        fig1 = visualizer.plot_model_comparison(classification_metrics, 'accuracy')
        fig1.savefig('results/classification_comparison.png', dpi=300, bbox_inches='tight')
        plt.close(fig1)
        print("Saved classification comparison plot")
    
    if regression_metrics:
        fig2 = visualizer.plot_model_comparison(regression_metrics, 'r2_score')
        fig2.savefig('results/regression_comparison.png', dpi=300, bbox_inches='tight')
        plt.close(fig2)
        print("Saved regression comparison plot")
    
    # Data distribution plots
    fig3 = visualizer.plot_data_distribution(X_iris, y_iris)
    fig3.savefig('results/iris_data_distribution.png', dpi=300, bbox_inches='tight')
    plt.close(fig3)
    print("Saved data distribution plot")
    
    # Feature importance for best models
    if best_clf and hasattr(model_manager.trained_models.get(f'classification_{best_clf[0]}'), 'feature_importances_'):
        best_clf_model = model_manager.trained_models[f'classification_{best_clf[0]}']
        fig4 = visualizer.plot_feature_importance(best_clf_model, X_iris.columns)
        if fig4:
            fig4.savefig('results/feature_importance_classification.png', dpi=300, bbox_inches='tight')
            plt.close(fig4)
            print("Saved feature importance plot")
    
    # 5. SAVE BEST MODELS
    print("\nSaving Best Models...")
    print("-" * 40)
    
    if best_clf:
        best_clf_model = model_manager.trained_models[f'classification_{best_clf[0]}']
        model_manager.save_model(f'best_classification_{best_clf[0]}', best_clf_model)
        print(f"Saved best classification model: {best_clf[0]}")
    
    if best_reg:
        best_reg_model = model_manager.trained_models[f'regression_{best_reg[0]}']
        model_manager.save_model(f'best_regression_{best_reg[0]}', best_reg_model)
        print(f"Saved best regression model: {best_reg[0]}")
    
    print("\nML Portfolio Project Complete!")
    print("Check the 'results/' folder for visualizations and 'models/' folder for saved models.")

if __name__ == "__main__":
    main()
