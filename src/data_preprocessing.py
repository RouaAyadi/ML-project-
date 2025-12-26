"""
Data Preprocessing Module
Contains functions for data cleaning, feature engineering, and encoding.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def create_target_variable(df):
    """
    Create the target variable 'is_international' from 'national_team' column.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    df : pandas.DataFrame
        Dataset with is_international column added
    """
    # Display sample
    print("Échantillon de la colonne 'national_team':")
    print(df[['name', 'national_team']].head(10))
    print(f"\nValeurs manquantes dans 'national_team': {df['national_team'].isnull().sum()}")
    
    # Create target variable
    df['is_international'] = df['national_team'].apply(
        lambda x: 0 if pd.isna(x) or x == '' else 1
    )
    
    print("\n" + "=" * 60)
    print("VARIABLE CIBLE CRÉÉE: is_international")
    print("=" * 60)
    print("\nDistribution de la variable cible:")
    print(df['is_international'].value_counts())
    print("\nPourcentages:")
    print(df['is_international'].value_counts(normalize=True) * 100)
    
    return df


def drop_irrelevant_columns(df):
    """
    Drop columns that are not relevant for prediction.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    df : pandas.DataFrame
        Dataset with irrelevant columns removed
    """
    columns_to_drop = [
        'name', 'full_name', 'birth_date', 'national_team',
        'national_team_position', 'national_jersey_number', 'national_rating'
    ]
    
    df = df.drop(columns=columns_to_drop, errors='ignore')
    print(f"✓ Colonnes supprimées. Nouvelles dimensions: {df.shape}")
    
    return df


def analyze_missing_values(df):
    """
    Analyze and display missing values in the dataset.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    missing_data : pandas.DataFrame
        DataFrame with missing value statistics
    """
    print("\n" + "=" * 60)
    print("ANALYSE DES VALEURS MANQUANTES")
    print("=" * 60)
    
    missing_data = pd.DataFrame({
        'Column': df.columns,
        'Missing_Count': df.isnull().sum(),
        'Missing_Percentage': (df.isnull().sum() / len(df)) * 100
    })
    
    missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values(
        'Missing_Percentage', ascending=False
    )
    
    print(missing_data.to_string(index=False))
    print(f"\nTotal de valeurs manquantes: {df.isnull().sum().sum()}")
    
    return missing_data


def remove_duplicates(df):
    """
    Check for and remove duplicate rows.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    df : pandas.DataFrame
        Dataset with duplicates removed
    """
    duplicates = df.duplicated().sum()
    print(f"Nombre de lignes dupliquées: {duplicates}")
    
    if duplicates > 0:
        df = df.drop_duplicates()
        print(f"✓ Doublons supprimés. Nouvelles dimensions: {df.shape}")
    else:
        print("✓ Aucun doublon détecté!")
    
    return df


def handle_missing_values(df):
    """
    Handle missing values in numeric and categorical columns.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    df : pandas.DataFrame
        Dataset with missing values handled
    """
    # Handle numeric columns
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    # Remove target variable from list
    if 'is_international' in numeric_cols:
        numeric_cols.remove('is_international')
    
    print(f"Nombre de colonnes numériques: {len(numeric_cols)}")
    print("\nRemplissage des valeurs manquantes avec la médiane...")
    
    for col in numeric_cols:
        if df[col].isnull().sum() > 0:
            median_value = df[col].median()
            df[col] = df[col].fillna(median_value)
            print(f"  - {col}: {df[col].isnull().sum()} valeurs manquantes restantes")
    
    print("\n✓ Valeurs numériques manquantes traitées!")
    
    # Handle categorical columns
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"Nombre de colonnes catégorielles: {len(categorical_cols)}")
    print(f"Colonnes: {categorical_cols}")
    
    print("\nRemplissage des valeurs manquantes avec 'Unknown'...")
    for col in categorical_cols:
        if df[col].isnull().sum() > 0:
            df[col] = df[col].fillna('Unknown')
            print(f"  - {col}: {df[col].isnull().sum()} valeurs manquantes restantes")
    
    print("\n✓ Valeurs catégorielles manquantes traitées!")
    
    return df


def verify_cleaning(df):
    """
    Verify the data cleaning process.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
    """
    print("\n" + "=" * 60)
    print("VÉRIFICATION FINALE APRÈS NETTOYAGE")
    print("=" * 60)
    print(f"Dimensions finales: {df.shape}")
    print(f"Valeurs manquantes totales: {df.isnull().sum().sum()}")
    print(f"\nDistribution de la variable cible:")
    print(f"\nÉquilibre des classes:")
    print(df['is_international'].value_counts(normalize=True) * 100)


def create_features(df):
    """
    Create new features through feature engineering.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    df : pandas.DataFrame
        Dataset with new features added
    """
    print("=" * 60)
    print("CRÉATION DE NOUVELLES FEATURES")
    print("=" * 60)
    
    # 1. BMI (Body Mass Index)
    if 'height_cm' in df.columns and 'weight_kgs' in df.columns:
        df['bmi'] = df['weight_kgs'] / ((df['height_cm'] / 100) ** 2)
        print("✓ BMI créé")
    
    # 2. Average skill
    skill_cols = ['crossing', 'finishing', 'heading_accuracy', 'short_passing', 'volleys',
                  'dribbling', 'curve', 'freekick_accuracy', 'long_passing', 'ball_control']
    existing_skill_cols = [col for col in skill_cols if col in df.columns]
    
    if len(existing_skill_cols) > 0:
        df['avg_skill'] = df[existing_skill_cols].mean(axis=1)
        print(f"✓ avg_skill créé (basé sur {len(existing_skill_cols)} variables)")
    
    # 3. Average physical attributes
    physical_cols = ['acceleration', 'sprint_speed', 'agility', 'stamina', 'strength', 'jumping']
    existing_physical_cols = [col for col in physical_cols if col in df.columns]
    
    if len(existing_physical_cols) > 0:
        df['avg_physical'] = df[existing_physical_cols].mean(axis=1)
        print(f"✓ avg_physical créé (basé sur {len(existing_physical_cols)} variables)")
    
    # 4. Potential gap
    if 'potential' in df.columns and 'overall_rating' in df.columns:
        df['potential_gap'] = df['potential'] - df['overall_rating']
        print("✓ potential_gap créé")
    
    # 5. Average defensive attributes
    defensive_cols = ['marking', 'standing_tackle', 'sliding_tackle', 'interceptions']
    existing_defensive_cols = [col for col in defensive_cols if col in df.columns]
    
    if len(existing_defensive_cols) > 0:
        df['avg_defensive'] = df[existing_defensive_cols].mean(axis=1)
        print(f"✓ avg_defensive créé (basé sur {len(existing_defensive_cols)} variables)")
    
    # 6. Average offensive attributes
    offensive_cols = ['finishing', 'shot_power', 'long_shots', 'positioning']
    existing_offensive_cols = [col for col in offensive_cols if col in df.columns]
    
    if len(existing_offensive_cols) > 0:
        df['avg_offensive'] = df[existing_offensive_cols].mean(axis=1)
        print(f"✓ avg_offensive créé (basé sur {len(existing_offensive_cols)} variables)")
    
    print(f"\n✓ Feature Engineering terminé! Dimensions: {df.shape}")
    
    return df


def encode_categorical_features(df):
    """
    Encode categorical variables using Label Encoding and One-Hot Encoding.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
        
    Returns:
    --------
    df : pandas.DataFrame
        Dataset with encoded categorical variables
    """
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if len(categorical_cols) > 0:
        print(f"Encodage de {len(categorical_cols)} variables catégorielles...")
        
        # Label Encoding for variables with few categories
        for col in categorical_cols:
            n_unique = df[col].nunique()
            
            if n_unique <= 10:  # Label encoding for < 10 categories
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                print(f"  - {col}: Label Encoded ({n_unique} catégories)")
            else:  # One-Hot Encoding for more categories
                # Keep only top 10 categories
                top_categories = df[col].value_counts().head(10).index
                df[col] = df[col].apply(lambda x: x if x in top_categories else 'Other')
                
                # One-Hot Encoding
                dummies = pd.get_dummies(df[col], prefix=col, drop_first=True)
                df = pd.concat([df, dummies], axis=1)
                df = df.drop(columns=[col])
                print(f"  - {col}: One-Hot Encoded ({n_unique} -> top 10 catégories)")
        
        print(f"\n✓ Encodage terminé! Dimensions finales: {df.shape}")
    else:
        print("✓ Aucune variable catégorielle à encoder")
    
    return df


def save_cleaned_data(df, filepath):
    """
    Save the cleaned dataset to a CSV file.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The cleaned dataset
    filepath : str
        Path to save the CSV file
    """
    df.to_csv(filepath, index=False)
    
    print("=" * 60)
    print("DONNÉES NETTOYÉES SAUVEGARDÉES")
    print("=" * 60)
    print(f"Fichier: {filepath}")
    print(f"Dimensions: {df.shape}")
    print(f"Colonnes: {df.columns.tolist()}")
