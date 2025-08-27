# 🤖 Machine Learning Portfolio Project

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3.0-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange.svg)](notebooks/)

A comprehensive machine learning project demonstrating classification, regression, and clustering techniques with multiple datasets and automated model comparisons.

## 🚀 Project Overview

This project showcases various machine learning techniques including:
- **Classification**: Multi-class classification on the Iris dataset
- **Regression**: Predicting continuous values using housing data
- **Clustering**: Unsupervised learning on synthetic datasets
- **Model Comparison**: Performance evaluation across multiple algorithms
- **Data Visualization**: Comprehensive EDA and results visualization

## 📁 Project Structure

```
ml-portfolio-project/
├── src/                          # Source code modules
│   ├── data_loader.py           # Data loading and preprocessing
│   ├── ml_models.py             # ML model implementations
│   └── visualizations.py        # Plotting and visualization utilities
├── notebooks/                    # Jupyter notebooks
│   └── exploratory_data_analysis.ipynb
├── data/                        # Dataset storage (auto-generated)
├── models/                      # Saved trained models
├── results/                     # Generated plots and results
├── main.py                      # Main execution script
├── requirements.txt             # Python dependencies
└── README.md                    # Project documentation
```

## 🛠️ Installation & Setup

1. **Clone or download the project**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the main script:**
   ```bash
   python main.py
   ```

## 📊 Datasets Used

### 1. Iris Dataset (Classification)
- **Task**: Multi-class classification
- **Features**: 4 numerical features (sepal/petal dimensions)
- **Classes**: 3 species of iris flowers
- **Samples**: 150

### 2. Housing Dataset (Regression)
- **Task**: Regression (price prediction)
- **Features**: 13 numerical features
- **Target**: Continuous house prices
- **Samples**: 506

### 3. Synthetic Dataset (Clustering)
- **Task**: Unsupervised clustering
- **Features**: Customizable number of features
- **Purpose**: Demonstrate clustering algorithms

## 🤖 Machine Learning Models

### Classification Models
- Random Forest Classifier
- Logistic Regression
- Support Vector Machine (SVM)
- K-Nearest Neighbors (KNN)
- Decision Tree
- Naive Bayes
- Gradient Boosting

### Regression Models
- Random Forest Regressor
- Linear Regression
- Ridge Regression
- Lasso Regression
- Support Vector Regression (SVR)
- KNN Regressor
- Decision Tree Regressor
- Gradient Boosting Regressor

### Clustering Models
- K-Means
- DBSCAN
- Agglomerative Clustering

## 📈 Evaluation Metrics

### Classification
- Accuracy
- Precision (weighted)
- Recall (weighted)
- F1-Score (weighted)
- ROC AUC (for binary classification)

### Regression
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- R² Score
- Root Mean Squared Error (RMSE)

### Clustering
- Silhouette Score
- Adjusted Rand Index (when true labels available)
- Number of clusters identified

## 🎯 Key Features

1. **Automated Model Training**: Train multiple models with a single command
2. **Performance Comparison**: Automatic evaluation and ranking of models
3. **Visualization Suite**: Comprehensive plots for data analysis and results
4. **Model Persistence**: Save and load trained models
5. **Modular Design**: Easy to extend with new models or datasets
6. **Jupyter Integration**: Interactive analysis notebooks

## 📊 Results Summary

| Task | Best Model | Performance | Dataset |
|------|------------|-------------|---------|
| **Classification** | SVM | 96.7% Accuracy | Iris (150 samples) |
| **Regression** | Random Forest | R² = 0.805 | California Housing (20K samples) |
| **Clustering** | K-Means | Silhouette = 0.514 | Synthetic (300 samples) |

## 📊 Generated Outputs

After running the project, you'll find:

### Results Directory
- `classification_comparison.png` - Model performance comparison
- `regression_comparison.png` - Regression model comparison
- `iris_data_distribution.png` - Data distribution analysis
- `feature_importance_classification.png` - Feature importance plots

### Models Directory
- Saved best-performing models in `.joblib` format
- Ready for deployment or further analysis

## 🔧 Usage Examples

### Basic Usage
```python
from src.data_loader import DataLoader
from src.ml_models import MLModelManager

# Load data
loader = DataLoader()
X, y, _ = loader.load_iris_dataset()

# Train models
manager = MLModelManager()
results = manager.train_classification_models(X, y)
```

### Custom Dataset
```python
# Use your own dataset
X_custom = pd.read_csv('your_data.csv')
y_custom = pd.read_csv('your_labels.csv')

# Preprocess and train
X_train, X_test, y_train, y_test = loader.preprocess_data(X_custom, y_custom)
results = manager.train_classification_models(X_train, y_train)
```

## 🎓 Learning Outcomes

This project demonstrates:
- **Data Preprocessing**: Scaling, splitting, and preparation techniques
- **Model Selection**: Comparing multiple algorithms systematically
- **Performance Evaluation**: Using appropriate metrics for different tasks
- **Visualization**: Creating informative plots for data science
- **Code Organization**: Modular, reusable ML pipeline design
- **Best Practices**: Model saving, documentation, and reproducibility

## 🚀 Future Enhancements

Potential extensions:
- Deep learning models (Neural Networks)
- Cross-validation and hyperparameter tuning
- Feature selection and engineering
- Ensemble methods
- Real-world dataset integration
- Web interface for model interaction
- Automated reporting generation

## 📝 Requirements

- Python 3.7+
- pandas, numpy, scikit-learn
- matplotlib, seaborn, plotly
- jupyter (for notebooks)
- joblib (for model persistence)

## 🤝 Contributing

This is a portfolio project, but suggestions for improvements are welcome!

---

**Author**: ML Portfolio Project  
**Purpose**: Demonstrate comprehensive machine learning skills  
**Last Updated**: August 2025
