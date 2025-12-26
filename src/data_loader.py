"""
Data Loading Module
Contains functions for loading and initial exploration of the FIFA players dataset.
"""

import pandas as pd
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath):
    """
    Load the FIFA players dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    df : pandas.DataFrame
        Loaded dataset
    """
    df = pd.read_csv(filepath)
    
    print("=" * 60)
    print("CHARGEMENT DES DONNÉES - RÉSUMÉ")
    print("=" * 60)
    print(f"Nombre de lignes: {df.shape[0]}")
    print(f"Nombre de colonnes: {df.shape[1]}")
    print(f"\nPremières lignes du dataset:")
    print(df.head())
    
    return df


def display_data_info(df):
    """
    Display information about the dataset.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset to analyze
    """
    print("\n" + "=" * 60)
    print("INFORMATIONS SUR LE DATASET")
    print("=" * 60)
    df.info()
    
    print("\n" + "=" * 60)
    print("STATISTIQUES DESCRIPTIVES")
    print("=" * 60)
    print(df.describe())
    
    print("\n" + "=" * 60)
    print("LISTE DES COLONNES")
    print("=" * 60)
    print(f"Total: {len(df.columns)} colonnes")
    print("\nColonnes disponibles:")
    for i, col in enumerate(df.columns, 1):
        print(f"{i:2d}. {col}")
