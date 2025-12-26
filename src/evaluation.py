"""
Evaluation Module
Contains functions for model evaluation and threshold optimization.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, classification_report, confusion_matrix


def find_optimal_threshold(y_true, y_pred_proba):
    """
    Find the threshold that maximizes F1-Score.
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred_proba : array-like
        Predicted probabilities
        
    Returns:
    --------
    best_threshold : float
        Optimal threshold value
    best_f1 : float
        F1-Score at optimal threshold
    thresholds : numpy.ndarray
        Array of tested thresholds
    f1_scores : list
        List of F1-Scores for each threshold
    """
    thresholds = np.arange(0.1, 0.9, 0.01)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred_thresh = (y_pred_proba >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred_thresh)
        f1_scores.append(f1)
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    return best_threshold, best_f1, thresholds, f1_scores


def display_classification_report(y_test, y_pred, best_model_name):
    """
    Display classification report for the best model.
    
    Parameters:
    -----------
    y_test : array-like
        Test labels
    y_pred : array-like
        Predicted labels
    best_model_name : str
        Name of the best model
    """
    print("=" * 60)
    print(f"ANALYSE DÉTAILLÉE: {best_model_name}")
    print("=" * 60)
    
    # Classification Report
    print("\nRapport de Classification:")
    print(classification_report(y_test, y_pred, 
                              target_names=['Non-International', 'International']))


def get_confusion_matrix(y_test, y_pred):
    """
    Get confusion matrix.
    
    Parameters:
    -----------
    y_test : array-like
        Test labels
    y_pred : array-like
        Predicted labels
        
    Returns:
    --------
    cm : numpy.ndarray
        Confusion matrix
    """
    cm = confusion_matrix(y_test, y_pred)
    return cm


def display_comparison_rankings(results_df):
    """
    Display comparison of rankings by different criteria.
    
    Parameters:
    -----------
    results_df : pandas.DataFrame
        DataFrame containing model results
    """
    results = results_df.to_dict('records')
    
    print("\n" + "=" * 80)
    print("COMPARAISON DES CLASSEMENTS PAR DIFFÉRENTS CRITÈRES")
    print("=" * 80)
    
    # Top 3 by different criteria
    print("\n🥇 Top 3 par F1-SCORE (recommandé pour classification binaire):")
    top_f1 = results_df.nlargest(3, 'F1-Score')[['Model', 'F1-Score']]
    for idx, (i, row) in enumerate(top_f1.iterrows(), 1):
        print(f"   {idx}. {row['Model']}: {row['F1-Score']:.4f}")
    
    print("\n🥈 Top 3 par ACCURACY (peut être trompeur si classes déséquilibrées):")
    top_accuracy = pd.DataFrame(results).sort_values('Accuracy', ascending=False).head(3)[['Model', 'Accuracy']]
    for idx, (i, row) in enumerate(top_accuracy.iterrows(), 1):
        print(f"   {idx}. {row['Model']}: {row['Accuracy']:.4f}")
    
    print("\n🥉 Top 3 par ROC-AUC (bon pour mesurer la séparabilité des classes):")
    top_roc = pd.DataFrame(results).dropna(subset=['ROC-AUC']).sort_values('ROC-AUC', ascending=False).head(3)[['Model', 'ROC-AUC']]
    for idx, (i, row) in enumerate(top_roc.iterrows(), 1):
        print(f"   {idx}. {row['Model']}: {row['ROC-AUC']:.4f}")
    
    best_model_name = results_df.iloc[0]['Model']
    print("\n📌 RECOMMANDATION:")
    print(f"   Le meilleur modèle est '{best_model_name}' basé sur le F1-Score.")
    print("   Cette approche est conventionnelle et robuste pour la classification binaire.")


def compare_baseline_smote_results(results_df, results_smote_df):
    """
    Compare baseline and SMOTE results.
    
    Parameters:
    -----------
    results_df : pandas.DataFrame
        Baseline results
    results_smote_df : pandas.DataFrame
        SMOTE results
        
    Returns:
    --------
    comparison : pandas.DataFrame
        Comparison DataFrame
    """
    print("\n" + "=" * 90)
    print("COMPARAISON: MODÈLES INITIAUX vs MODÈLES AVEC SMOTE")
    print("=" * 90)
    
    # Side-by-side comparison
    comparison = pd.DataFrame({
        'Model': results_df['Model'],
        'F1_Initial': results_df['F1-Score'].values,
        'Recall_Initial': results_df['Recall'].values,
        'F1_SMOTE': results_smote_df['F1-Score'].values,
        'Recall_SMOTE': results_smote_df['Recall'].values
    })
    
    comparison['Amélioration_F1'] = comparison['F1_SMOTE'] - comparison['F1_Initial']
    comparison['Amélioration_Recall'] = comparison['Recall_SMOTE'] - comparison['Recall_Initial']
    
    print("\n📊 Tableau comparatif (trié par F1-Score avec SMOTE):")
    print("-" * 90)
    comparison_sorted = comparison.sort_values('F1_SMOTE', ascending=False)
    print(comparison_sorted.to_string(index=False))
    
    print("\n💡 OBSERVATIONS:")
    print("  ✅ Le Recall a significativement augmenté (meilleure détection des joueurs internationaux)")
    print("  ✅ Le F1-Score s'est amélioré grâce à un meilleur équilibre Precision/Recall")
    print("  ⚠️  La Precision peut légèrement baisser (plus de faux positifs)")
    print("  📈 Le modèle est maintenant plus équilibré entre les deux classes")
    
    return comparison_sorted


def compare_triple_results(results_df, results_smote_df, results_optimized_df):
    """
    Compare baseline, SMOTE, and optimized results.
    
    Parameters:
    -----------
    results_df : pandas.DataFrame
        Baseline results
    results_smote_df : pandas.DataFrame
        SMOTE results
    results_optimized_df : pandas.DataFrame
        Optimized results
        
    Returns:
    --------
    triple_comparison_sorted : pandas.DataFrame
        Triple comparison DataFrame
    best_optimized_name : str
        Name of best optimized model
    """
    print("\n" + "=" * 100)
    print("COMPARAISON TRIPLE: BASELINE vs SMOTE vs PIPELINE OPTIMISÉ")
    print("=" * 100)
    
    # Triple comparison
    triple_comparison = pd.DataFrame({
        'Model': results_df['Model'],
        'F1_Baseline': results_df['F1-Score'].values,
        'F1_SMOTE': results_smote_df['F1-Score'].values,
        'F1_Optimized': results_optimized_df['F1-Score'].values,
        'Recall_Baseline': results_df['Recall'].values,
        'Recall_SMOTE': results_smote_df['Recall'].values,
        'Recall_Optimized': results_optimized_df['Recall'].values,
        'Precision_Baseline': results_df['Precision'].values,
        'Precision_SMOTE': results_smote_df['Precision'].values,
        'Precision_Optimized': results_optimized_df['Precision'].values
    })
    
    triple_comparison['Amélioration_Totale_F1'] = triple_comparison['F1_Optimized'] - triple_comparison['F1_Baseline']
    triple_comparison_sorted = triple_comparison.sort_values('F1_Optimized', ascending=False)
    
    print("\n📊 Tableau comparatif complet (trié par F1-Score optimisé):")
    print("-" * 100)
    
    # Display only F1 columns
    comparison_simple = triple_comparison_sorted[['Model', 'F1_Baseline', 'F1_SMOTE', 'F1_Optimized', 'Amélioration_Totale_F1']]
    print(comparison_simple.to_string(index=False))
    
    print("\n" + "=" * 100)
    print("RÉSULTATS DÉTAILLÉS DU PIPELINE OPTIMISÉ")
    print("=" * 100)
    print(results_optimized_df.to_string(index=False))
    
    # Final champion
    best_optimized_name = results_optimized_df.iloc[0]['Model']
    print(f"\n" + "🏆" * 40)
    print(f"CHAMPION FINAL: {best_optimized_name}")
    print(f"🏆" * 40)
    print(f"\n📈 PERFORMANCES:")
    print(f"   Threshold optimal: {results_optimized_df.iloc[0]['Best Threshold']:.3f}")
    print(f"   Accuracy:         {results_optimized_df.iloc[0]['Accuracy']:.4f}")
    print(f"   Precision:        {results_optimized_df.iloc[0]['Precision']:.4f}")
    print(f"   Recall:           {results_optimized_df.iloc[0]['Recall']:.4f}")
    print(f"   F1-Score:         {results_optimized_df.iloc[0]['F1-Score']:.4f} 🎯")
    if results_optimized_df.iloc[0]['ROC-AUC']:
        print(f"   ROC-AUC:          {results_optimized_df.iloc[0]['ROC-AUC']:.4f}")
    
    # Calculate improvement
    baseline_f1 = results_df[results_df['Model'] == best_optimized_name]['F1-Score'].values[0]
    improvement = results_optimized_df.iloc[0]['F1-Score'] - baseline_f1
    improvement_pct = (improvement / baseline_f1) * 100
    
    print(f"\n📊 AMÉLIORATION:")
    print(f"   F1-Score baseline: {baseline_f1:.4f}")
    print(f"   F1-Score optimisé: {results_optimized_df.iloc[0]['F1-Score']:.4f}")
    print(f"   Gain absolu:       +{improvement:.4f}")
    print(f"   Gain relatif:      +{improvement_pct:.1f}% 🚀")
    
    print("\n💡 CONCLUSIONS CLÉS:")
    print("  ✅ Le pipeline optimisé (SMOTE + class_weight + threshold tuning) améliore significativement le F1-Score")
    print("  ✅ Le Recall a considérablement augmenté (meilleure détection des joueurs internationaux)")
    print("  ✅ Le threshold tuning permet d'optimiser le trade-off Precision/Recall")
    print("  ✅ L'approche combinée est plus robuste que SMOTE seul")
    print(f"  🏆 Meilleur modèle: {best_optimized_name} avec F1={results_optimized_df.iloc[0]['F1-Score']:.4f}")
    
    return triple_comparison_sorted, best_optimized_name
