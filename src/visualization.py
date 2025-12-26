"""
Visualization Module
Contains all plotting functions for data analysis and model evaluation.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def plot_class_distribution(y, title="Distribution des Joueurs Internationaux vs Non-Internationaux"):
    """
    Plot the distribution of the target variable.
    
    Parameters:
    -----------
    y : pandas.Series
        Target variable
    title : str
        Title for the plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    y.value_counts().plot(kind='bar', ax=axes[0], color=['skyblue', 'salmon'])
    axes[0].set_title(title, fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Type de Joueur (0=Non-International, 1=International)')
    axes[0].set_ylabel('Nombre de joueurs')
    axes[0].set_xticklabels(['Non-International', 'International'], rotation=0)
    
    # Pie chart
    y.value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%', 
                         colors=['skyblue', 'salmon'], labels=['Non-International', 'International'])
    axes[1].set_title('Pourcentage des Joueurs Internationaux', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('')
    
    plt.tight_layout()
    plt.show()


def plot_missing_values(missing_data):
    """
    Plot missing values visualization.
    
    Parameters:
    -----------
    missing_data : pandas.DataFrame
        DataFrame with missing value statistics
    """
    plt.figure(figsize=(12, 6))
    missing_cols = missing_data.head(15)  # Top 15 columns with missing values
    
    if len(missing_cols) > 0:
        plt.barh(missing_cols['Column'], missing_cols['Missing_Percentage'])
        plt.xlabel('Pourcentage de valeurs manquantes (%)')
        plt.title('Top 15 - Colonnes avec valeurs manquantes')
        plt.tight_layout()
        plt.show()
    else:
        print("✓ Aucune valeur manquante!")


def plot_feature_comparisons(df, available_features):
    """
    Plot boxplots comparing features between international and non-international players.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
    available_features : list
        List of available features to plot
    """
    if len(available_features) > 0:
        # Comparison of distributions between international and non-international players
        fig, axes = plt.subplots(2, 4, figsize=(18, 10))
        axes = axes.ravel()
        
        for i, feature in enumerate(available_features[:8]):
            df.boxplot(column=feature, by='is_international', ax=axes[i])
            axes[i].set_title(f'{feature}')
            axes[i].set_xlabel('is_international (0=Non, 1=Oui)')
            axes[i].get_figure().suptitle('')
        
        plt.suptitle('Comparaison des Caractéristiques: Joueurs Internationaux vs Non-Internationaux', 
                     fontsize=14, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.show()
    else:
        print("Variables clés non disponibles dans le dataset")


def plot_correlation_matrix(df):
    """
    Plot correlation matrix heatmap.
    
    Parameters:
    -----------
    df : pandas.DataFrame
        The dataset
    """
    # Calculate correlation matrix for numeric variables
    numeric_df = df.select_dtypes(include=['int64', 'float64'])
    
    plt.figure(figsize=(16, 12))
    correlation_matrix = numeric_df.corr()
    
    # Display only correlations with target variable
    if 'is_international' in correlation_matrix.columns:
        target_corr = correlation_matrix['is_international'].sort_values(ascending=False)
        
        print("=" * 60)
        print("TOP 15 - CORRÉLATIONS AVEC 'is_international'")
        print("=" * 60)
        print(target_corr.head(15))
        
        # Heatmap of full correlation matrix
        sns.heatmap(correlation_matrix, annot=False, cmap='coolwarm', center=0, 
                    square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        plt.title('Matrice de Corrélation des Variables Numériques', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.show()


def plot_model_comparison(results_df):
    """
    Plot comparison of model performances.
    
    Parameters:
    -----------
    results_df : pandas.DataFrame
        DataFrame containing model results
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Accuracy
    axes[0, 0].barh(results_df['Model'], results_df['Accuracy'], color='steelblue')
    axes[0, 0].set_xlabel('Accuracy')
    axes[0, 0].set_title('Comparaison des Accuracy', fontweight='bold')
    axes[0, 0].set_xlim([0, 1])
    
    # 2. F1-Score
    axes[0, 1].barh(results_df['Model'], results_df['F1-Score'], color='darkorange')
    axes[0, 1].set_xlabel('F1-Score')
    axes[0, 1].set_title('Comparaison des F1-Scores', fontweight='bold')
    axes[0, 1].set_xlim([0, 1])
    
    # 3. ROC-AUC
    roc_data = results_df.dropna(subset=['ROC-AUC'])
    axes[1, 0].barh(roc_data['Model'], roc_data['ROC-AUC'], color='green')
    axes[1, 0].set_xlabel('ROC-AUC')
    axes[1, 0].set_title('Comparaison des ROC-AUC', fontweight='bold')
    axes[1, 0].set_xlim([0, 1])
    
    # 4. Multiple metrics
    metrics_plot = results_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score']].set_index('Model')
    metrics_plot.plot(kind='bar', ax=axes[1, 1], width=0.8)
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].set_title('Comparaison de Toutes les Métriques', fontweight='bold')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    plt.show()


def plot_class_imbalance(y):
    """
    Plot class imbalance visualization.
    
    Parameters:
    -----------
    y : pandas.Series
        Target variable
    """
    class_distribution = y.value_counts()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Bar chart
    axes[0].bar(['Non-International', 'International'], class_distribution.values, 
                color=['skyblue', 'coral'])
    axes[0].set_ylabel('Nombre de joueurs')
    axes[0].set_title('Distribution des Classes (Valeurs absolues)', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Pie chart
    axes[1].pie(class_distribution.values, labels=['Non-International', 'International'], 
                autopct='%1.1f%%', colors=['skyblue', 'coral'], startangle=90)
    axes[1].set_title('Distribution des Classes (Pourcentages)', fontweight='bold')
    
    plt.tight_layout()
    plt.show()


def plot_smote_comparison(comparison_sorted, results_smote_df):
    """
    Plot comparison before and after SMOTE.
    
    Parameters:
    -----------
    comparison_sorted : pandas.DataFrame
        Sorted comparison DataFrame
    results_smote_df : pandas.DataFrame
        Results with SMOTE
    """
    # Best model with SMOTE
    best_smote_name = results_smote_df.iloc[0]['Model']
    print(f"\n🏆 MEILLEUR MODÈLE AVEC SMOTE: {best_smote_name}")
    print(f"   F1-Score: {results_smote_df.iloc[0]['F1-Score']:.4f}")
    print(f"   Recall:   {results_smote_df.iloc[0]['Recall']:.4f}")
    print(f"   Precision: {results_smote_df.iloc[0]['Precision']:.4f}")
    print(f"   Accuracy: {results_smote_df.iloc[0]['Accuracy']:.4f}")
    
    # Comparative visualization
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # F1-Score comparison
    x = np.arange(len(comparison_sorted))
    width = 0.35
    
    axes[0].barh(x - width/2, comparison_sorted['F1_Initial'], width, 
                 label='Sans SMOTE', color='steelblue', alpha=0.8)
    axes[0].barh(x + width/2, comparison_sorted['F1_SMOTE'], width, 
                 label='Avec SMOTE', color='darkorange', alpha=0.8)
    axes[0].set_yticks(x)
    axes[0].set_yticklabels(comparison_sorted['Model'])
    axes[0].set_xlabel('F1-Score')
    axes[0].set_title('Comparaison F1-Score: Avant/Après SMOTE', fontweight='bold')
    axes[0].legend()
    axes[0].set_xlim([0, 1])
    axes[0].grid(axis='x', alpha=0.3)
    
    # Recall comparison
    axes[1].barh(x - width/2, comparison_sorted['Recall_Initial'], width, 
                 label='Sans SMOTE', color='steelblue', alpha=0.8)
    axes[1].barh(x + width/2, comparison_sorted['Recall_SMOTE'], width, 
                 label='Avec SMOTE', color='coral', alpha=0.8)
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(comparison_sorted['Model'])
    axes[1].set_xlabel('Recall')
    axes[1].set_title('Comparaison Recall: Avant/Après SMOTE', fontweight='bold')
    axes[1].legend()
    axes[1].set_xlim([0, 1])
    axes[1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_triple_comparison(triple_comparison_sorted):
    """
    Plot triple comparison: Baseline vs SMOTE vs Optimized.
    
    Parameters:
    -----------
    triple_comparison_sorted : pandas.DataFrame
        Sorted triple comparison DataFrame
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    
    # 1. F1-Score: Triple comparison
    x = np.arange(len(triple_comparison_sorted))
    width = 0.25
    
    axes[0, 0].barh(x - width, triple_comparison_sorted['F1_Baseline'], width, 
                    label='Baseline', color='steelblue', alpha=0.7)
    axes[0, 0].barh(x, triple_comparison_sorted['F1_SMOTE'], width, 
                    label='SMOTE', color='darkorange', alpha=0.7)
    axes[0, 0].barh(x + width, triple_comparison_sorted['F1_Optimized'], width, 
                    label='Pipeline Optimisé', color='forestgreen', alpha=0.7)
    axes[0, 0].set_yticks(x)
    axes[0, 0].set_yticklabels(triple_comparison_sorted['Model'])
    axes[0, 0].set_xlabel('F1-Score')
    axes[0, 0].set_title('Évolution du F1-Score: Baseline → SMOTE → Optimisé', fontweight='bold', fontsize=12)
    axes[0, 0].legend()
    axes[0, 0].set_xlim([0, 1])
    axes[0, 0].grid(axis='x', alpha=0.3)
    
    # 2. Recall: Triple comparison
    axes[0, 1].barh(x - width, triple_comparison_sorted['Recall_Baseline'], width, 
                    label='Baseline', color='steelblue', alpha=0.7)
    axes[0, 1].barh(x, triple_comparison_sorted['Recall_SMOTE'], width, 
                    label='SMOTE', color='coral', alpha=0.7)
    axes[0, 1].barh(x + width, triple_comparison_sorted['Recall_Optimized'], width, 
                    label='Pipeline Optimisé', color='crimson', alpha=0.7)
    axes[0, 1].set_yticks(x)
    axes[0, 1].set_yticklabels(triple_comparison_sorted['Model'])
    axes[0, 1].set_xlabel('Recall')
    axes[0, 1].set_title('Évolution du Recall: Baseline → SMOTE → Optimisé', fontweight='bold', fontsize=12)
    axes[0, 1].legend()
    axes[0, 1].set_xlim([0, 1])
    axes[0, 1].grid(axis='x', alpha=0.3)
    
    # 3. Precision: Triple comparison
    axes[1, 0].barh(x - width, triple_comparison_sorted['Precision_Baseline'], width, 
                    label='Baseline', color='steelblue', alpha=0.7)
    axes[1, 0].barh(x, triple_comparison_sorted['Precision_SMOTE'], width, 
                    label='SMOTE', color='gold', alpha=0.7)
    axes[1, 0].barh(x + width, triple_comparison_sorted['Precision_Optimized'], width, 
                    label='Pipeline Optimisé', color='darkgoldenrod', alpha=0.7)
    axes[1, 0].set_yticks(x)
    axes[1, 0].set_yticklabels(triple_comparison_sorted['Model'])
    axes[1, 0].set_xlabel('Precision')
    axes[1, 0].set_title('Évolution de la Precision: Baseline → SMOTE → Optimisé', fontweight='bold', fontsize=12)
    axes[1, 0].legend()
    axes[1, 0].set_xlim([0, 1])
    axes[1, 0].grid(axis='x', alpha=0.3)
    
    # 4. Total F1-Score improvement
    colors = ['forestgreen' if x > 0 else 'crimson' for x in triple_comparison_sorted['Amélioration_Totale_F1']]
    axes[1, 1].barh(triple_comparison_sorted['Model'], triple_comparison_sorted['Amélioration_Totale_F1'], 
                    color=colors, alpha=0.7)
    axes[1, 1].axvline(x=0, color='black', linestyle='--', linewidth=1)
    axes[1, 1].set_xlabel('Amélioration du F1-Score')
    axes[1, 1].set_title('Gain Total du F1-Score (Optimisé - Baseline)', fontweight='bold', fontsize=12)
    axes[1, 1].grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(cm, best_model_name):
    """
    Plot confusion matrix.
    
    Parameters:
    -----------
    cm : numpy.ndarray
        Confusion matrix
    best_model_name : str
        Name of the best model
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Confusion matrix (numbers)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Non-International', 'International'],
                yticklabels=['Non-International', 'International'])
    axes[0].set_title(f'Matrice de Confusion - {best_model_name}', fontweight='bold')
    axes[0].set_ylabel('Vraie Classe')
    axes[0].set_xlabel('Classe Prédite')
    
    # Confusion matrix (percentages)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_percent, annot=True, fmt='.2%', cmap='Oranges', ax=axes[1],
                xticklabels=['Non-International', 'International'],
                yticklabels=['Non-International', 'International'])
    axes[1].set_title(f'Matrice de Confusion (%) - {best_model_name}', fontweight='bold')
    axes[1].set_ylabel('Vraie Classe')
    axes[1].set_xlabel('Classe Prédite')
    
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_test, y_pred_proba_best, best_model_name):
    """
    Plot ROC curve.
    
    Parameters:
    -----------
    y_test : array-like
        Test labels
    y_pred_proba_best : array-like
        Predicted probabilities
    best_model_name : str
        Name of the best model
    """
    from sklearn.metrics import roc_auc_score
    
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba_best)
    roc_auc_best = roc_auc_score(y_test, y_pred_proba_best)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc_best:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Taux de Faux Positifs (FPR)')
    plt.ylabel('Taux de Vrais Positifs (TPR)')
    plt.title(f'Courbe ROC - {best_model_name}', fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
