"""
Metrics calculation for TruthLens3 ML pipeline.
"""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve
from typing import Dict, Union

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Compute standard classification metrics.
    """
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    try:
        auc_roc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc_roc = 0.0
        
    try:
        auc_pr = average_precision_score(y_true, y_prob)
    except ValueError:
        auc_pr = 0.0
        
    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_accuracy = (rec + specificity) / 2.0
    else:
        specificity = 0.0
        balanced_accuracy = acc
        
    return {
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'auc_roc': auc_roc,
        'auc_pr': auc_pr,
        'specificity': specificity,
        'balanced_accuracy': balanced_accuracy
    }

def find_optimal_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Find two optimal thresholds for three-tier classification per SRS A-2.
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    
    # High threshold: Maximize Youden's J statistic
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    threshold_high = thresholds[optimal_idx]
    
    # Low threshold: Specificity >= 0.95 (FPR <= 0.05)
    specificities = 1 - fpr
    valid_idx = np.where(specificities >= 0.95)[0]
    if len(valid_idx) > 0:
        threshold_low = thresholds[valid_idx[-1]]
    else:
        threshold_low = threshold_high
        
    # Ensure logical consistency
    if threshold_low > threshold_high:
        threshold_low, threshold_high = threshold_high, threshold_low
        
    return {
        'threshold_low': float(threshold_low),
        'threshold_high': float(threshold_high)
    }

def classify_three_tier(y_prob: np.ndarray, thresholds: Dict[str, float]) -> np.ndarray:
    """
    Classify probabilities into three tiers based on thresholds.
    """
    result = np.full(y_prob.shape, 'Inconclusive', dtype=object)
    result[y_prob < thresholds['threshold_low']] = 'Likely Authentic'
    result[y_prob > thresholds['threshold_high']] = 'Likely AI-Generated'
    return result

def three_tier_report(y_true: np.ndarray, y_prob: np.ndarray, thresholds: Dict[str, float]) -> Dict[str, Union[int, float, Dict]]:
    """
    Generate report for three-tier classification containing counts, accuracies and stats.
    """
    predictions = classify_three_tier(y_prob, thresholds)
    
    total = len(y_true)
    authentic_mask = (predictions == 'Likely Authentic')
    inconclusive_mask = (predictions == 'Inconclusive')
    ai_generated_mask = (predictions == 'Likely AI-Generated')
    
    counts = {
        'Likely Authentic': int(np.sum(authentic_mask)),
        'Inconclusive': int(np.sum(inconclusive_mask)),
        'Likely AI-Generated': int(np.sum(ai_generated_mask))
    }
    
    # y_true 0 = Authentic, 1 = AI-Generated
    auth_correct = np.sum((y_true[authentic_mask] == 0)) if counts['Likely Authentic'] > 0 else 0
    auth_acc = float(auth_correct / counts['Likely Authentic']) if counts['Likely Authentic'] > 0 else 0.0
    
    ai_correct = np.sum((y_true[ai_generated_mask] == 1)) if counts['Likely AI-Generated'] > 0 else 0
    ai_acc = float(ai_correct / counts['Likely AI-Generated']) if counts['Likely AI-Generated'] > 0 else 0.0
    
    overall_decisive = counts['Likely Authentic'] + counts['Likely AI-Generated']
    overall_correct = auth_correct + ai_correct
    decisive_acc = float(overall_correct / overall_decisive) if overall_decisive > 0 else 0.0
    
    return {
        'counts': counts,
        'proportions': {k: float(v/total) if total > 0 else 0.0 for k, v in counts.items()},
        'accuracies': {
            'Likely Authentic': auth_acc,
            'Likely AI-Generated': ai_acc,
            'decisive_accuracy': decisive_acc
        },
        'decisive_rate': float(overall_decisive / total) if total > 0 else 0.0
    }

def format_metrics_table(metrics: Dict[str, float]) -> str:
    """
    Format metrics into a pretty table string.
    """
    table = []
    table.append(f"{'Metric':<25} | {'Value':<10}")
    table.append("-" * 40)
    for k, v in metrics.items():
        name = k.replace('_', ' ').title()
        table.append(f"{name:<25} | {v:.4f}")
    return "\n".join(table)
