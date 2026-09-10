"""
Ablation study for TruthLens3 ML pipeline.
"""
import json
import csv
from pathlib import Path
import logging
from typing import Dict, Any
import copy
from ml.data.dataloader import create_dataloaders
from ml.models.multidomain_model import MultiDomainModel
from ml.evaluation.evaluator import Evaluator

class AblationStudy:
    ABLATION_CONFIGS = {
        'baseline_rgb': {'spatial': True, 'frequency': False, 'residual': False},
        'frequency_only': {'spatial': False, 'frequency': True, 'residual': False},
        'residual_only': {'spatial': False, 'frequency': False, 'residual': True},
        'rgb_frequency': {'spatial': True, 'frequency': True, 'residual': False},
        'rgb_residual': {'spatial': True, 'frequency': False, 'residual': True},
        'frequency_residual': {'spatial': False, 'frequency': True, 'residual': True},
        'full_multidomain': {'spatial': True, 'frequency': True, 'residual': True},
    }

    def __init__(self, base_config: dict, data_dir: str, output_base_dir: str, device: str = 'cpu', logger: logging.Logger = None):
        self.base_config = base_config
        self.data_dir = data_dir
        self.output_base_dir = Path(output_base_dir)
        self.device = device
        self.logger = logger or logging.getLogger(__name__)

    def run_single_ablation(self, name: str, branch_config: dict) -> Dict[str, Any]:
        """
        Train and evaluate a model with specific branch configuration.
        """
        self.logger.info(f"Running ablation: {name}")
        exp_dir = self.output_base_dir / name
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        config = copy.deepcopy(self.base_config)
        config['branches'] = branch_config
        
        with open(exp_dir / 'config.yaml', 'w') as f:
            json.dump(config, f, indent=4)
            
        model = MultiDomainModel(config)
        
        dataloaders = create_dataloaders([self.data_dir], config)
        train_loader = dataloaders.get('train')
        val_loader = dataloaders.get('val')
        
        # Place for trainer code 
        # trainer = Trainer(model, train_loader, val_loader, config)
        # trainer.train()
        
        evaluator = Evaluator(model, self.device, self.logger)
        results = evaluator.evaluate_and_save(val_loader, str(exp_dir))
        
        with open(exp_dir / 'results.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            for k, v in results['metrics'].items():
                writer.writerow([k, v])
                
        return results['metrics']

    def run_all(self) -> Dict[str, Dict[str, float]]:
        """
        Run all ablation experiments.
        """
        all_results = {}
        for name, branch_config in self.ABLATION_CONFIGS.items():
            metrics = self.run_single_ablation(name, branch_config)
            all_results[name] = metrics
            
        self.save_results(all_results)
        
        report = self.generate_comparison_table(all_results)
        with open(self.output_base_dir / 'ablation_summary.txt', 'w') as f:
            f.write(report)
            
        return all_results

    def generate_comparison_table(self, results: Dict[str, Dict[str, float]]) -> str:
        """
        Format comparison table.
        """
        if not results:
            return "No results to display."
            
        metrics_keys = list(next(iter(results.values())).keys())
        display_keys = ['accuracy', 'auc_roc', 'f1_score'] if 'accuracy' in metrics_keys else metrics_keys[:3]
        
        lines = []
        lines.append("Ablation Study Comparison")
        lines.append("=========================\n")
        
        header = f"{'Experiment':<25} | " + " | ".join([f"{k:<10}" for k in display_keys])
        lines.append(header)
        lines.append("-" * len(header))
        
        for exp, metrics in results.items():
            row = f"{exp:<25} | " + " | ".join([f"{metrics.get(k, 0.0):.4f}{' ':>4}" for k in display_keys])
            lines.append(row)
            
        return "\n".join(lines)

    def save_results(self, results: Dict[str, Dict[str, float]]):
        """
        Save all results to output directory.
        """
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        with open(self.output_base_dir / 'all_ablation_results.json', 'w') as f:
            json.dump(results, f, indent=4)
