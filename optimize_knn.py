"""
KNN Model Optimization Script
Optimizes K-Nearest Neighbors classifier and saves the best model for deployment
"""

import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)

print("=" * 80)
print("🎯 KNN MODEL OPTIMIZATION")
print("=" * 80)

# Load data
print("\n📊 Loading data...")
df = pd.read_csv('data/fifa_players_cleaned.csv')
print(f"✓ Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")

# Prepare data
X = df.drop(columns=['is_international'])
y = df['is_international']
feature_names = X.columns.tolist()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Train set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Features scaled")

# Baseline KNN
print("\n" + "=" * 80)
print("📈 BASELINE KNN PERFORMANCE")
print("=" * 80)

baseline_knn = KNeighborsClassifier()
baseline_knn.fit(X_train_scaled, y_train)
y_pred_baseline = baseline_knn.predict(X_test_scaled)

baseline_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_baseline),
    'Precision': precision_score(y_test, y_pred_baseline),
    'Recall': recall_score(y_test, y_pred_baseline),
    'F1-Score': f1_score(y_test, y_pred_baseline),
    'ROC-AUC': roc_auc_score(y_test, baseline_knn.predict_proba(X_test_scaled)[:, 1])
}

print("\nBaseline KNN (default parameters):")
for metric, value in baseline_metrics.items():
    print(f"  {metric}: {value:.4f}")

# GridSearchCV for hyperparameter optimization
print("\n" + "=" * 80)
print("⚡ OPTIMIZING KNN WITH GRIDSEARCHCV")
print("=" * 80)

param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan', 'minkowski'],
    'p': [1, 2],
    'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute']
}

print(f"\nSearching through {np.prod([len(v) for v in param_grid.values()])} parameter combinations...")
print("This may take a few minutes...\n")

grid_search = GridSearchCV(
    KNeighborsClassifier(),
    param_grid=param_grid,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print("\n✓ Grid search completed!")
print(f"\n🏆 BEST PARAMETERS:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

# Evaluate optimized model
print("\n" + "=" * 80)
print("📊 OPTIMIZED KNN PERFORMANCE")
print("=" * 80)

best_knn = grid_search.best_estimator_
y_pred_optimized = best_knn.predict(X_test_scaled)
y_pred_proba = best_knn.predict_proba(X_test_scaled)[:, 1]

optimized_metrics = {
    'Accuracy': accuracy_score(y_test, y_pred_optimized),
    'Precision': precision_score(y_test, y_pred_optimized),
    'Recall': recall_score(y_test, y_pred_optimized),
    'F1-Score': f1_score(y_test, y_pred_optimized),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba)
}

print("\nOptimized KNN:")
for metric, value in optimized_metrics.items():
    improvement = value - baseline_metrics[metric]
    print(f"  {metric}: {value:.4f} ({improvement:+.4f})")

# Cross-validation
cv_scores = cross_val_score(best_knn, X_train_scaled, y_train, cv=5, scoring='f1')
print(f"\n  CV F1-Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

# Confusion Matrix
print("\n📋 CONFUSION MATRIX:")
cm = confusion_matrix(y_test, y_pred_optimized)
print(cm)

# Classification Report
print("\n📋 CLASSIFICATION REPORT:")
print(classification_report(y_test, y_pred_optimized, target_names=['Not International', 'International']))

# Save the model
print("\n" + "=" * 80)
print("💾 SAVING MODEL FOR DEPLOYMENT")
print("=" * 80)

with open('models/best_model.pkl', 'wb') as f:
    pickle.dump(best_knn, f)
print("✓ Model saved: models/best_model.pkl")

with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved: models/scaler.pkl")

with open('models/feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("✓ Feature names saved: models/feature_names.pkl")

print("\n" + "=" * 80)
print("✅ KNN OPTIMIZATION COMPLETED!")
print("=" * 80)
print(f"\n🎯 Final F1-Score: {optimized_metrics['F1-Score']:.4f}")
print(f"📈 Improvement: {optimized_metrics['F1-Score'] - baseline_metrics['F1-Score']:+.4f}")
print(f"📁 Model ready for deployment!")

