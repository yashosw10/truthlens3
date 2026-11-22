import os
import json
from pathlib import Path

def audit_dataset():
    base_dir = Path(r"e:\truthlens3\datasets\processed\exp4")
    
    audit = {
        "train": {"real_count": 0, "fake_generators": {}, "identifiers": set()},
        "test": {"real_count": 0, "fake_generators": {}, "identifiers": set()}
    }
    
    for split in ["train", "test"]:
        split_dir = base_dir / split
        
        # Count reals
        real_dir = split_dir / "real"
        if real_dir.exists():
            for f in real_dir.glob("*.jpg"):
                audit[split]["real_count"] += 1
                audit[split]["identifiers"].add(f.name)
                
        # Count fakes
        ai_dir = split_dir / "ai_generated"
        if ai_dir.exists():
            for f in ai_dir.glob("*.jpg"):
                parts = f.stem.split("_")
                # train_SD15_123.jpg or test_BigGAN_123.jpg
                if len(parts) >= 3:
                    gen = parts[1]
                    audit[split]["fake_generators"][gen] = audit[split]["fake_generators"].get(gen, 0) + 1
                audit[split]["identifiers"].add(f.name)
                
    train_ids = audit["train"]["identifiers"]
    test_ids = audit["test"]["identifiers"]
    
    overlap = train_ids.intersection(test_ids)
    
    # Check generator bleed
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
    
    print("\n" + "="*50)
    print("EXP-4 DATASET INTEGRITY AUDIT REPORT")
    print("="*50)
    print("Train Generators:", report["generator_distribution"]["train"])
    print("Test Generators:", report["generator_distribution"]["test"])
    print("Train Reals:", report["real_distribution"]["train"])
    print("Test Reals:", report["real_distribution"]["test"])
    print("Zero Generator Bleed:", report["verification"]["is_zero_generator_bleed"])
    print("Zero File Duplicate Bleed:", report["verification"]["is_zero_file_bleed"])
    print("="*50)
    
    out_file = base_dir / "dataset_audit.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=4)
    print(f"Report saved to {out_file}")

if __name__ == "__main__":
    audit_dataset()
