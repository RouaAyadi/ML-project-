"""
Model Training Module
Contains functions for model definitions and training.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.base import clone


def get_models():
    """
    Get dictionary of baseline ML models.
    
    Returns:
    --------
    models : dict
        Dictionary of model name: model object
    """
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'K-Nearest Neighbors': KNeighborsClassifier(),
        'Naive Bayes': GaussianNB()
    }
    
    print("=" * 60)
    print("MODÈLES À TESTER")
    print("=" * 60)
    for i, (name, model) in enumerate(models.items(), 1):
        print(f"{i}. {name}")
    
    return models


def get_balanced_models():
    """
    Get dictionary of ML models with class_weight='balanced'.
    
    Returns:
    --------
    models_balanced : dict
        Dictionary of balanced model name: model object
    """
    models_balanced = {
        'Logistic Regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),  # No direct class_weight
        'KNN': KNeighborsClassifier(),  # No class_weight
        'Naive Bayes': GaussianNB()  # No class_weight
    }
    
    return models_balanced


def train_models(models, X_train_scaled, y_train, X_test_scaled, y_test):
    """
    Train and evaluate all models on baseline data.
    
    Parameters:
    -----------
    models : dict
        Dictionary of models to train
    X_train_scaled : numpy.ndarray
        Scaled training features
    y_train : pandas.Series
        Training target
    X_test_scaled : numpy.ndarray
        Scaled test features
    y_test : pandas.Series
        Test target
        
    Returns:
    --------
    results : list
        List of dictionaries containing model results
    """
    results = []
    
    print("\n" + "=" * 60)
    print("ENTRAÎNEMENT ET ÉVALUATION DES MODÈLES")
    print("=" * 60)
    
    for name, model in models.items():
        print(f"\n🔄 Entraînement de {name}...")
        
        # Training
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        # Store results
        results.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'CV Mean': cv_mean,
            'CV Std': cv_std
        })
        
        print(f"  ✓ Accuracy: {accuracy:.4f}")
        print(f"  ✓ Precision: {precision:.4f}")
        print(f"  ✓ Recall: {recall:.4f}")
        print(f"  ✓ F1-Score: {f1:.4f}")
        if roc_auc:
            print(f"  ✓ ROC-AUC: {roc_auc:.4f}")
        print(f"  ✓ CV Accuracy: {cv_mean:.4f} (+/- {cv_std:.4f})")
    
    print("\n✅ Tous les modèles ont été entraînés!")
    
    return results


def train_models_with_smote(models, X_train_smote, y_train_smote, X_test_scaled, y_test):
    """
    Train and evaluate all models on SMOTE-balanced data.
    
    Parameters:
    -----------
    models : dict
        Dictionary of models to train
    X_train_smote : numpy.ndarray
        SMOTE-balanced training features
    y_train_smote : pandas.Series
        SMOTE-balanced training target
    X_test_scaled : numpy.ndarray
        Scaled test features
    y_test : pandas.Series
        Test target
        
    Returns:
    --------
    results_smote : list
        List of dictionaries containing model results with SMOTE
    """
    results_smote = []
    
    print("\n" + "=" * 80)
    print("ENTRAÎNEMENT DES MODÈLES AVEC SMOTE")
    print("=" * 80)
    
    for name, model in models.items():
        print(f"\n🔄 Entraînement de {name} avec SMOTE...")
        
        # Reinitialize model to avoid conflicts
        model_clone = clone(model)
        
        # Training on balanced data
        model_clone.fit(X_train_smote, y_train_smote)
        
        # Predictions on test set (unchanged)
        y_pred = model_clone.predict(X_test_scaled)
        y_pred_proba = model_clone.predict_proba(X_test_scaled)[:, 1] if hasattr(model_clone, 'predict_proba') else None
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        
        # Cross-validation on balanced data
        cv_scores = cross_val_score(model_clone, X_train_smote, y_train_smote, cv=5, scoring='f1')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        # Store results
        results_smote.append({
            'Model': name,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc,
            'CV Mean': cv_mean,
            'CV Std': cv_std
        })
        
        print(f"  ✓ Accuracy: {accuracy:.4f}")
        print(f"  ✓ Precision: {precision:.4f}")
        print(f"  ✓ Recall: {recall:.4f} ⬆️")
        print(f"  ✓ F1-Score: {f1:.4f}")
        if roc_auc:
            print(f"  ✓ ROC-AUC: {roc_auc:.4f}")
    
    print("\n✅ Tous les modèles ont été réentraînés avec SMOTE!")
    
    return results_smote


def train_optimized_models(models_balanced, X_train_smote, y_train_smote, X_test_scaled, y_test, find_optimal_threshold):
    """
    Train models with SMOTE + class_weight + threshold tuning.
    
    Parameters:
    -----------
    models_balanced : dict
        Dictionary of balanced models to train
    X_train_smote : numpy.ndarray
        SMOTE-balanced training features
    y_train_smote : pandas.Series
        SMOTE-balanced training target
    X_test_scaled : numpy.ndarray
        Scaled test features
    y_test : pandas.Series
        Test target
    find_optimal_threshold : function
        Function to find optimal threshold
        
    Returns:
    --------
    results_optimized : list
        List of dictionaries containing optimized model results
    """
    results_optimized = []
    
    print("\n" + "=" * 80)
    print("PIPELINE OPTIMISÉ: SMOTE + CLASS_WEIGHT='BALANCED' + THRESHOLD TUNING")
    print("=" * 80)
    
    for name, model in models_balanced.items():
        print(f"\n{'='*80}")
        print(f"🚀 Modèle: {name}")
        print(f"{'='*80}")
        
        # Clone the model
        model_clone = clone(model)
        
        # 1️⃣ Train on SMOTE data
        print(f"  1️⃣ Entraînement sur données SMOTE...")
        model_clone.fit(X_train_smote, y_train_smote)
        
        # 2️⃣ Probability predictions
        if hasattr(model_clone, 'predict_proba'):
            y_pred_proba = model_clone.predict_proba(X_test_scaled)[:, 1]
            
            # 3️⃣ Optimize threshold
            print(f"  2️⃣ Optimisation du threshold...")
            best_threshold, best_f1_thresh, thresholds, f1_scores = find_optimal_threshold(y_test, y_pred_proba)
            
            # Predictions with optimal threshold
            y_pred_optimized = (y_pred_proba >= best_threshold).astype(int)
            
            print(f"     ✓ Threshold optimal: {best_threshold:.3f}")
            print(f"     ✓ F1-Score attendu: {best_f1_thresh:.4f}")
        else:
            # For models without predict_proba
            y_pred_optimized = model_clone.predict(X_test_scaled)
            y_pred_proba = None
            best_threshold = 0.5
            best_f1_thresh = f1_score(y_test, y_pred_optimized)
            print(f"  ⚠️  Pas de predict_proba, threshold=0.5 par défaut")
        
        # 4️⃣ Final metrics
        print(f"  3️⃣ Évaluation finale...")
        accuracy_opt = accuracy_score(y_test, y_pred_optimized)
        precision_opt = precision_score(y_test, y_pred_optimized)
        recall_opt = recall_score(y_test, y_pred_optimized)
        f1_opt = f1_score(y_test, y_pred_optimized)
        roc_auc_opt = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
        
        # Store results
        results_optimized.append({
            'Model': name,
            'Best Threshold': best_threshold,
            'Accuracy': accuracy_opt,
            'Precision': precision_opt,
            'Recall': recall_opt,
            'F1-Score': f1_opt,
            'ROC-AUC': roc_auc_opt
        })
        
        print(f"\n  📊 RÉSULTATS FINAUX:")
        print(f"     • Accuracy:  {accuracy_opt:.4f}")
        print(f"     • Precision: {precision_opt:.4f}")
        print(f"     • Recall:    {recall_opt:.4f}")
        print(f"     • F1-Score:  {f1_opt:.4f} 🎯")
        if roc_auc_opt:
            print(f"     • ROC-AUC:   {roc_auc_opt:.4f}")
    
    print("\n" + "=" * 80)
    print("✅ PIPELINE OPTIMISÉ COMPLET POUR TOUS LES MODÈLES!")
    print("=" * 80)
    
    return results_optimized


def display_model_comparison(results):
    """
    Display comparison of model performances.
    
    Parameters:
    -----------
    results : list
        List of dictionaries containing model results
        
    Returns:
    --------
    results_df : pandas.DataFrame
        DataFrame with sorted results
    best_model_name : str
        Name of the best model
    """
    # Create DataFrame with results
    results_df = pd.DataFrame(results)
    
    # Sort by F1-Score
    results_df = results_df.sort_values('F1-Score', ascending=False)
    
    print("\n" + "=" * 90)
    print("TABLEAU COMPARATIF DES PERFORMANCES")
    print("=" * 90)
    print("Trié par F1-Score (métrique standard pour classification binaire)")
    print("-" * 90)
    print(results_df.to_string(index=False))
    
    # Identify best model based on F1-Score
    best_model_name = results_df.iloc[0]['Model']
    print(f"\n🏆 MEILLEUR MODÈLE: {best_model_name}")
    print(f"   F1-Score: {results_df.iloc[0]['F1-Score']:.4f}")
    print(f"   Accuracy: {results_df.iloc[0]['Accuracy']:.4f}")
    print(f"   Precision: {results_df.iloc[0]['Precision']:.4f}")
    print(f"   Recall: {results_df.iloc[0]['Recall']:.4f}")
    if results_df.iloc[0]['ROC-AUC']:
        print(f"   ROC-AUC: {results_df.iloc[0]['ROC-AUC']:.4f}")
    
    print("\n💡 POURQUOI F1-SCORE?")
    print("   Le F1-Score est la métrique conventionnelle pour la classification binaire car:")
    print("   • Il équilibre Precision (éviter faux positifs) et Recall (détecter tous les vrais positifs)")
    print("   • Il est plus robuste que l'Accuracy face aux classes déséquilibrées")
    print("   • C'est la moyenne harmonique de Precision et Recall: F1 = 2 * (Precision * Recall) / (Precision + Recall)")
    
    return results_df, best_model_name
