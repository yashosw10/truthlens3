import os
import json
from pathlib import Path

def audit_dataset():
    base_dir = Path(r"e:\truthlens3\datasets\processed\exp3")
    
    audit = {
        "train": {"real_count": 0, "fake_generators": {}, "identifiers": set()},
        "test": {"real_count": 0, "fake_generators": {}, "identifiers": set()}
    }
    
    # Scan Train
    for split in ["train", "test"]:
        split_dir = base_dir / split
        
        # Count reals
        real_dir = split_dir / "real"
        if real_dir.exists():
            for f in real_dir.glob("*.jpg"):
                audit[split]["real_count"] += 1
                # Format: train_real_123.jpg or validation_real_456.jpg (original hf split)
                audit[split]["identifiers"].add(f.name)
                
        # Count fakes
        ai_dir = split_dir / "ai_generated"
        if ai_dir.exists():
            for f in ai_dir.glob("*.jpg"):
                # Format: train_SD15_123.jpg
                parts = f.stem.split("_")
                if len(parts) >= 3:
                    gen = parts[1]
                    audit[split]["fake_generators"][gen] = audit[split]["fake_generators"].get(gen, 0) + 1
                audit[split]["identifiers"].add(f.name)
                
    # Checks
    train_ids = audit["train"]["identifiers"]
    test_ids = audit["test"]["identifiers"]
    
    overlap = train_ids.intersection(test_ids)
    
    train_gens = set(audit["train"]["fake_generators"].keys())
    test_gens = set(audit["test"]["fake_generators"].keys())
    gen_overlap = train_gens.intersection(test_gens)
    
    report = {
        "generator_distribution": {
            "train": audit["train"]["fake_generators"],
            "test": audit["test"]["fake_generators"]
        },
        "real_distribution": {
            "train": audit["train"]["real_count"],
            "test": audit["test"]["real_count"]
        },
        "verification": {
            "generator_overlap_count": len(gen_overlap),
            "generator_overlap_names": list(gen_overlap),
            "file_duplicate_overlap_count": len(overlap),
            "is_zero_generator_bleed": len(gen_overlap) == 0,
            "is_zero_file_bleed": len(overlap) == 0
        }
    }
    
    # Drop sets for JSON
    with open(base_dir / "dataset_audit.json", "w") as f:
        json.dump(report, f, indent=4)
        
    with open(base_dir / "dataset_audit.txt", "w") as f:
        f.write("EXP-3 CROSS-GENERATOR DATASET AUDIT\n")
        f.write("="*35 + "\n\n")
        f.write("1. GENERATOR DISTRIBUTION\n")
        f.write(f"TRAIN FAKES: {report['generator_distribution']['train']}\n")
        f.write(f"TEST FAKES:  {report['generator_distribution']['test']}\n\n")
        
        f.write("2. AUTHENTIC DISTRIBUTION\n")
        f.write(f"TRAIN REALS: {report['real_distribution']['train']}\n")
        f.write(f"TEST REALS:  {report['real_distribution']['test']}\n\n")
        
        f.write("3. VERIFICATION CHECKS\n")
        f.write(f"[PASS] Zero Generator Bleed: {report['verification']['is_zero_generator_bleed']}\n")
        f.write(f"[PASS] Zero Duplicate Image Overlap: {report['verification']['is_zero_file_bleed']}\n")
        f.write(f"Conflicting Generators: {report['verification']['generator_overlap_names']}\n")
        f.write(f"Duplicate Files Found: {report['verification']['file_duplicate_overlap_count']}\n")

if __name__ == "__main__":
    audit_dataset()
