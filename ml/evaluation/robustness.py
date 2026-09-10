"""
Robustness evaluation suite for TruthLens3 ML pipeline.
"""
import json
from pathlib import Path
import logging
from typing import Dict, Any, Callable
from ml.evaluation.evaluator import Evaluator
from ml.data.dataloader import create_single_dataloader
import copy

class RobustnessEvaluator:
    def __init__(self, model, device='cpu', logger=None):
        self.model = model
        self.device = device
        self.logger = logger or logging.getLogger(__name__)
        self.evaluator = Evaluator(model, device, self.logger)

    def evaluate_degradation(self, test_dir: str, config: dict, degradation_fn: Callable, degradation_params: list, output_dir: str = None) -> Dict[str, Any]:
        """
        Evaluate model under specific degradation at various parameters.
        """
        results = {}
        
        for param in degradation_params:
            self.logger.info(f"Testing degradation with param: {param}")
            test_config = copy.deepcopy(config)
            test_config = degradation_fn(test_config, param)
            
            dataloader = create_single_dataloader(test_dir, test_config, split='test')
            res = self.evaluator.evaluate(dataloader)
            results[str(param)] = res['metrics']
            
        if output_dir:
            out_path = Path(output_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            with open(out_path / 'degradation_results.json', 'w') as f:
                json.dump(results, f, indent=4)
                
        return results

    def full_robustness_suite(self, test_dir: str, config: dict, output_dir: str) -> Dict[str, Any]:
        """
        Run all standard degradation tests.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        suite_results = {}
        
        def apply_jpeg(cfg, q):
            cfg['transforms'] = cfg.get('transforms', []) + [{'name': 'JpegCompression', 'quality': q}]
            return cfg
            
        def apply_downscale(cfg, f):
            cfg['transforms'] = cfg.get('transforms', []) + [{'name': 'Downscale', 'factor': f}]
            return cfg
            
        def apply_blur(cfg, s):
            cfg['transforms'] = cfg.get('transforms', []) + [{'name': 'GaussianBlur', 'sigma': s}]
            return cfg
            
        def apply_noise(cfg, s):
            cfg['transforms'] = cfg.get('transforms', []) + [{'name': 'GaussianNoise', 'std': s}]
            return cfg
            
        tests = {
            'jpeg_compression': (apply_jpeg, [10, 20, 30, 50, 70, 90]),
            'downscaling': (apply_downscale, [0.25, 0.5, 0.75]),
            'gaussian_blur': (apply_blur, [1.0, 2.0, 3.0, 5.0]),
            'gaussian_noise': (apply_noise, [5, 10, 20, 30])
        }
        
        for deg_type, (deg_fn, params) in tests.items():
            self.logger.info(f"Running robustness test: {deg_type}")
            deg_out_dir = output_path / deg_type
            res = self.evaluate_degradation(test_dir, config, deg_fn, params, str(deg_out_dir))
            suite_results[deg_type] = res
            
        with open(output_path / 'full_robustness_suite.json', 'w') as f:
            json.dump(suite_results, f, indent=4)
            
        report = self.generate_robustness_report(suite_results)
        with open(output_path / 'robustness_report.txt', 'w') as f:
            f.write(report)
            
        return suite_results

    def generate_robustness_report(self, results: Dict[str, Any]) -> str:
        """
        Format results as a readable text report.
        """
        lines = []
        lines.append("Robustness Evaluation Report")
        lines.append("============================\n")
        
        for deg_type, params_results in results.items():
            lines.append(f"Degradation Type: {deg_type}")
            lines.append("-" * (18 + len(deg_type)))
            lines.append(f"{'Parameter':<15} | {'Accuracy':<10} | {'AUC-ROC':<10}")
            lines.append("-" * 40)
            
            for param, metrics in params_results.items():
                acc = metrics.get('accuracy', 0.0)
                auc = metrics.get('auc_roc', 0.0)
                lines.append(f"{param:<15} | {acc:.4f}     | {auc:.4f}")
            lines.append("\n")
            
        return "\n".join(lines)
