import os
import time
import json
from pathlib import Path
from datasets import Dataset
import pyarrow.compute as pc

def main():
    cache_dir = Path(r"e:\truthlens3\datasets\hf_cache")
    out_dir = Path(r"e:\truthlens3\datasets\processed\exp8")
    
    test_real_dir = out_dir / "real"
    test_ai_dir = out_dir / "ai_generated"
    
    test_real_dir.mkdir(parents=True, exist_ok=True)
    test_ai_dir.mkdir(parents=True, exist_ok=True)
    
    # Target generators for modern/unseen challenge
    # 1: ADM, 7: VQDM, 8: Wukong
    gen_names = {1: "ADM", 7: "VQDM", 8: "Wukong"}
    target_gens = {1, 7, 8}
    
    # We want 1000 per generator and 3000 real
    TARGET_PER_GEN = 1000
    TARGET_REAL = 3000
    
    gen_counts = {1: 0, 7: 0, 8: 0}
    real_count = 0
    
    print("Extracting EXP-8 Modern Generator Challenge Benchmark...")
    t0 = time.time()
    
    arrow_files = sorted(list(cache_dir.rglob("*.arrow")))
    for f in arrow_files:
        ds = Dataset.from_file(str(f))
        table = ds.data.table
        bytes_col = pc.struct_field(table.column("image"), "bytes")
        gen_col = table.column("generator")
        
        for raw_bytes_scalar, gen_scalar in zip(bytes_col, gen_col):
            gen_idx = gen_scalar.as_py()
            data = raw_bytes_scalar.as_py()
            
            if gen_idx == 0:
                if real_count < TARGET_REAL:
                    real_count += 1
                    dest = test_real_dir / f"test_real_{real_count:06d}.jpg"
                    with open(dest, "wb") as fp:
                        fp.write(data)
                        
            elif gen_idx in target_gens:
                if gen_counts[gen_idx] < TARGET_PER_GEN:
                    gen_counts[gen_idx] += 1
                    name = gen_names[gen_idx]
                    dest = test_ai_dir / f"test_{name}_{gen_counts[gen_idx]:06d}.jpg"
                    with open(dest, "wb") as fp:
                        fp.write(data)
                        
        if real_count >= TARGET_REAL and all(c >= TARGET_PER_GEN for c in gen_counts.values()):
            break
            
    t1 = time.time()
    print(f"Extraction completed in {t1 - t0:.2f}s!")
    print(f"Summary:")
    print(f"  Holdout Real: {real_count}")
    for idx, name in gen_names.items():
        print(f"  {name}: {gen_counts[idx]}")

if __name__ == "__main__":
    main()
