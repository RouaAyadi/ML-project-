"""
Data Preparation Module
Contains functions for train-test split, scaling, and SMOTE application.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE


def prepare_train_test_split(df):
    """
    Separate features and target, then split into train and test sets.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The cleaned dataset
        
    Returns:
    --------
    X : pandas.DataFrame
        Features
    y : pandas.Series
        Target variable
    X_train : pandas.DataFrame
        Training features
    X_test : pandas.DataFrame
        Test features
    y_train : pandas.Series
        Training target
    y_test : pandas.Series
        Test target
    """
    # Separate features (X) and target (y)
    X = df.drop(columns=['is_international'])
    y = df['is_international']
    
    print("=" * 60)
    print("PRÉPARATION DES DONNÉES POUR LE MODELING")
    print("=" * 60)
    print(f"Features (X): {X.shape}")
    print(f"Target (y): {y.shape}")
    print(f"\nDistribution de y:")
    print(y.value_counts())
    
    # Split train/test (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\nDonnées d'entraînement: {X_train.shape}")
    print(f"Données de test: {X_test.shape}")
    print(f"\nDistribution train:")
    print(y_train.value_counts(normalize=True) * 100)
    print(f"\nDistribution test:")
    print(y_test.value_counts(normalize=True) * 100)
    
    return X, y, X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """
    Normalize features using StandardScaler.
    
    Parameters:
    -----------
    X_train : pandas.DataFrame or numpy.ndarray
        Training features
    X_test : pandas.DataFrame or numpy.ndarray
        Test features
        
    Returns:
    --------
    X_train_scaled : numpy.ndarray
        Scaled training features
    X_test_scaled : numpy.ndarray
        Scaled test features
    scaler : StandardScaler
        Fitted scaler object
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("✓ Normalisation effectuée avec StandardScaler")
    print(f"Shape X_train_scaled: {X_train_scaled.shape}")
    print(f"Shape X_test_scaled: {X_test_scaled.shape}")
    
    return X_train_scaled, X_test_scaled, scaler


def analyze_class_imbalance(y):
    """
    Analyze and display class imbalance in the target variable.
    
    Parameters:
    -----------
    y : pandas.Series
        Target variable
    """
    print("=" * 80)
    print("ANALYSE DU DÉSÉQUILIBRE DES CLASSES")
    print("=" * 80)
    
    # Distribution of classes
    class_distribution = y.value_counts()
    class_percentages = y.value_counts(normalize=True) * 100
    
    print("\n📊 Distribution des classes:")
    print(f"  Classe 0 (Non-International): {class_distribution[0]} ({class_percentages[0]:.2f}%)")
    print(f"  Classe 1 (International):     {class_distribution[1]} ({class_percentages[1]:.2f}%)")
    
    # Calculate imbalance ratio
    imbalance_ratio = class_distribution[0] / class_distribution[1]
    print(f"\n⚠️  Ratio de déséquilibre: {imbalance_ratio:.2f}:1")
    print(f"    La classe majoritaire est {imbalance_ratio:.1f} fois plus représentée")
    
    print("\n💡 CONSÉQUENCES:")
    print("  • Les modèles privilégient la classe majoritaire (Non-International)")
    print("  • Le Recall de la classe minoritaire (International) est faible")
    print("  • Le F1-Score global est pénalisé")
    print("\n🔧 SOLUTIONS À APPLIQUER:")
    print("  1. SMOTE (Synthetic Minority Over-sampling Technique)")
    print("  2. Class weights (pénaliser plus les erreurs sur la classe minoritaire)")
    print("  3. Combinaison des deux approches")


def apply_smote(X_train_scaled, y_train):
    """
    Apply SMOTE to balance the training data.
    
    Parameters:
    -----------
    X_train_scaled : numpy.ndarray
        Scaled training features
    y_train : pandas.Series
        Training target
        
    Returns:
    --------
    X_train_smote : numpy.ndarray
        SMOTE-balanced training features
    y_train_smote : pandas.Series
        SMOTE-balanced training target
    """
    print("=" * 80)
    print("APPLICATION DE SMOTE (Synthetic Minority Over-sampling Technique)")
    print("=" * 80)
    
    # Apply SMOTE on training data
    smote = SMOTE(random_state=42, k_neighbors=5)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)
    
    print("\n📊 Distribution AVANT SMOTE:")
    print(f"  Classe 0: {(y_train == 0).sum()}")
    print(f"  Classe 1: {(y_train == 1).sum()}")
    print(f"  Total: {len(y_train)}")
    
    print("\n📊 Distribution APRÈS SMOTE:")
    print(f"  Classe 0: {(y_train_smote == 0).sum()}")
    print(f"  Classe 1: {(y_train_smote == 1).sum()}")
    print(f"  Total: {len(y_train_smote)}")
    
    print("\n✅ Les classes sont maintenant équilibrées!")
    print("⚠️  Note: SMOTE est appliqué UNIQUEMENT sur les données d'entraînement")
    print("          Les données de test restent inchangées pour une évaluation réaliste")
    
    return X_train_smote, y_train_smote
