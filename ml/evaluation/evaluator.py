"""
Model Evaluator for TruthLens3 ML pipeline.
"""
import torch
import numpy as np
import json
import csv
from pathlib import Path
import logging
from typing import Dict, Optional, Any
from collections import defaultdict
from ml.evaluation.metrics import compute_metrics, find_optimal_thresholds, three_tier_report, format_metrics_table
from ml.data.splits import create_cv_folds
from ml.data.dataloader import create_single_dataloader

class Evaluator:
    """
    Evaluator for single or multidomain models.
    """
    def __init__(self, model: torch.nn.Module, device: str = 'cpu', logger: Optional[logging.Logger] = None):
        self.model = model
        self.device = device
        self.logger = logger or logging.getLogger(__name__)

    def evaluate(self, dataloader, thresholds: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Evaluate model on dataloader.
        """
        self.model.eval()
        self.model.to(self.device)
        
        all_preds = []
        all_probs = []
        all_targets = []
        
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, dict) and 'label' in batch:
                    targets = batch['label'].to(self.device)
                    inputs = {k: v.to(self.device) for k, v in batch.items() if k != 'label'}
                    if hasattr(self.model, 'predict_proba'):
                        probs = self.model.predict_proba(**inputs)
                    else:
                        logits = self.model(**inputs)
                        probs = torch.sigmoid(logits)
                else:
                    inputs, targets = batch
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    if hasattr(self.model, 'predict_proba'):
                        probs = self.model.predict_proba(inputs)
                    else:
                        logits = self.model(inputs)
                        probs = torch.sigmoid(logits)
                
                preds = (probs > 0.5).long()
                
                all_probs.extend(probs.cpu().numpy().tolist())
                all_preds.extend(preds.cpu().numpy().tolist())
                all_targets.extend(targets.cpu().numpy().tolist())
                
        y_true = np.array(all_targets).flatten()
        y_prob = np.array(all_probs).flatten()
        y_pred = np.array(all_preds).flatten()
        
        metrics = compute_metrics(y_true, y_pred, y_prob)
        
        if thresholds is None:
            thresholds = find_optimal_thresholds(y_true, y_prob)
            
        three_tier = three_tier_report(y_true, y_prob, thresholds)
        
        return {
            'metrics': metrics,
            'thresholds': thresholds,
            'three_tier_report': three_tier,
            'predictions': y_pred.tolist(),
            'probabilities': y_prob.tolist(),
            'targets': y_true.tolist()
        }

    def evaluate_and_save(self, dataloader, output_dir: str, thresholds: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        Evaluate model and save results.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        self.logger.info("Starting evaluation...")
        results = self.evaluate(dataloader, thresholds)
        
        # Save metrics
        metrics_file = output_path / 'metrics.json'
        with open(metrics_file, 'w') as f:
            json.dump({
                'metrics': results['metrics'],
                'thresholds': results['thresholds'],
                'three_tier_report': results['three_tier_report']
            }, f, indent=4)
            
        # Save predictions
        preds_file = output_path / 'predictions.csv'
        with open(preds_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Target', 'Probability', 'Prediction'])
            for t, p, pred in zip(results['targets'], results['probabilities'], results['predictions']):
                writer.writerow([t, p, pred])
                
        # Save summary report
        summary_file = output_path / 'summary.txt'
        with open(summary_file, 'w') as f:
            f.write("Model Evaluation Summary\n")
            f.write("========================\n\n")
            f.write(format_metrics_table(results['metrics']))
            f.write("\n\nThresholds:\n")
            for k, v in results['thresholds'].items():
                f.write(f"{k}: {v:.4f}\n")
            
        self.logger.info(f"Evaluation results saved to {output_dir}")
        return results

    def cross_validate(self, model_class, config: dict, data_dir: str, n_folds: int = 10) -> Dict[str, Any]:
        """
        Perform k-fold cross validation.
        """
        folds = create_cv_folds(data_dir, n_folds=n_folds, seed=config.get('seed', 42))
        all_metrics = defaultdict(list)
        
        self.logger.info(f"Starting {n_folds}-fold cross-validation...")
        for fold_idx, fold_splits in enumerate(folds):
            self.logger.info(f"Fold {fold_idx+1}/{n_folds}")
            # Placeholder for training logic that would be injected here.
            # model = model_class(config)
            # train_loader = create_single_dataloader(fold_splits['train'], config, 'train')
            # val_loader = create_single_dataloader(fold_splits['val'], config, 'val')
            # # trainer...
            # self.model = model
            # res = self.evaluate(val_loader)
            # for k, v in res['metrics'].items():
            #     all_metrics[k].append(v)
            pass
            
        agg_metrics = {}
        for k, v in all_metrics.items():
            agg_metrics[f"{k}_mean"] = float(np.mean(v)) if v else 0.0
            agg_metrics[f"{k}_std"] = float(np.std(v)) if v else 0.0
            
        return agg_metrics
