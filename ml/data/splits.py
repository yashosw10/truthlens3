import os
import shutil
from pathlib import Path
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
import numpy as np

def create_splits(data_dir: str | Path, ratios: list[float] = [0.7, 0.15, 0.15], seed: int = 42, output_dir: str | Path = None) -> dict:
    """
    Create stratified train/val/test splits.
    """
    data_dir = Path(data_dir)
    real_dir = data_dir / 'real'
    ai_dir = data_dir / 'ai_generated'
    
    files = []
    labels = []
    
    if real_dir.exists():
        for p in real_dir.rglob('*'):
            if p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                files.append(str(p))
                labels.append(0)
                
    if ai_dir.exists():
        for p in ai_dir.rglob('*'):
            if p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                files.append(str(p))
                labels.append(1)
                
    files = np.array(files)
    labels = np.array(labels)
    
    test_val_ratio = ratios[1] + ratios[2]
    
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_val_ratio, random_state=seed)
    train_idx, val_test_idx = next(sss.split(files, labels))
    
    files_train = files[train_idx]
    labels_train = labels[train_idx]
    
    files_val_test = files[val_test_idx]
    labels_val_test = labels[val_test_idx]
    
    val_ratio_in_val_test = ratios[1] / test_val_ratio
    
    sss_val = StratifiedShuffleSplit(n_splits=1, test_size=1 - val_ratio_in_val_test, random_state=seed)
    val_idx, test_idx = next(sss_val.split(files_val_test, labels_val_test))
    
    files_val = files_val_test[val_idx]
    files_test = files_val_test[test_idx]
    
    splits = {
        'train': files_train.tolist(),
        'val': files_val.tolist(),
        'test': files_test.tolist()
    }
    
    if output_dir:
        out_dir = Path(output_dir)
        for split_name, split_files in splits.items():
            for f in split_files:
                f_path = Path(f)
                label_name = 'real' if 'real' in f_path.parts else 'ai_generated'
                dest_dir = out_dir / split_name / label_name
                dest_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest_dir / f_path.name)
                
    return splits

def create_cv_folds(data_dir: str | Path, n_folds: int = 10, seed: int = 42) -> list[dict]:
    """
    Create stratified k-fold cross validation splits.
    """
    data_dir = Path(data_dir)
    real_dir = data_dir / 'real'
    ai_dir = data_dir / 'ai_generated'
    
    files = []
    labels = []
    
    if real_dir.exists():
        for p in real_dir.rglob('*'):
            if p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                files.append(str(p))
                labels.append(0)
                
    if ai_dir.exists():
        for p in ai_dir.rglob('*'):
            if p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                files.append(str(p))
                labels.append(1)
                
    files = np.array(files)
    labels = np.array(labels)
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    
    folds = []
    for train_idx, val_idx in skf.split(files, labels):
        folds.append({
            'train': files[train_idx].tolist(),
            'val': files[val_idx].tolist()
        })
        
    return folds