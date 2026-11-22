import os
import time
import json
from pathlib import Path
from datasets import Dataset
import pyarrow.compute as pc

def main():
    cache_dir = Path(r"e:\truthlens3\datasets\hf_cache")
    out_dir = Path(r"e:\truthlens3\datasets\processed\exp4")
    
    # Target directories
    train_real_dir = out_dir / "train" / "real"
    train_ai_dir = out_dir / "train" / "ai_generated"
    test_real_dir = out_dir / "test" / "real"
    test_ai_dir = out_dir / "test" / "ai_generated"
    
    for d in [train_real_dir, train_ai_dir, test_real_dir, test_ai_dir]:
        d.mkdir(parents=True, exist_ok=True)
        
    gen_names = {
        0: "Real",
        1: "ADM",
        2: "BigGAN",
        3: "GLIDE",
        4: "Midjourney",
        5: "SD14",
        6: "SD15",
        7: "VQDM",
        8: "Wukong"
    }
    
    # Train targets: SD15 (6), Midjourney (4)
    # Test targets: BigGAN (2), GLIDE (3)
    train_fake_gens = {4, 6}
    test_fake_gens = {2, 3}
    
    # Real split: first 12,237 to train, rest to test
    TRAIN_REAL_LIMIT = 12237
    
    real_count = 0
    train_fake_counts = {4: 0, 6: 0}
    test_fake_counts = {2: 0, 3: 0}
    
    print("Starting direct stream extraction from HuggingFace cache...")
    t0 = time.time()
    
    arrow_files = sorted(list(cache_dir.rglob("*.arrow")))
    print(f"Found {len(arrow_files)} arrow cache shards.")
    
    for f in arrow_files:
        ds = Dataset.from_file(str(f))
        table = ds.data.table
        bytes_col = pc.struct_field(table.column("image"), "bytes")
        gen_col = table.column("generator")
        
        # Iterate over records
        for raw_bytes_scalar, gen_scalar in zip(bytes_col, gen_col):
            gen_idx = gen_scalar.as_py()
            data = raw_bytes_scalar.as_py()
            
            if gen_idx == 0:
                # Real image
                real_count += 1
                if real_count <= TRAIN_REAL_LIMIT:
                    dest = train_real_dir / f"train_real_{real_count}.jpg"
                else:
                    test_idx = real_count - TRAIN_REAL_LIMIT
                    dest = test_real_dir / f"test_real_{test_idx}.jpg"
                with open(dest, "wb") as fp:
                    fp.write(data)
                    
            elif gen_idx in train_fake_gens:
                # SD15 or Midjourney -> Train
                train_fake_counts[gen_idx] += 1
                gen_name = gen_names[gen_idx]
                dest = train_ai_dir / f"train_{gen_name}_{train_fake_counts[gen_idx]}.jpg"
                with open(dest, "wb") as fp:
                    fp.write(data)
                    
            elif gen_idx in test_fake_gens:
                # BigGAN or GLIDE -> Test
                test_fake_counts[gen_idx] += 1
                gen_name = gen_names[gen_idx]
                dest = test_ai_dir / f"test_{gen_name}_{test_fake_counts[gen_idx]}.jpg"
                with open(dest, "wb") as fp:
                    fp.write(data)
                    
    t1 = time.time()
    print(f"Extraction completed in {t1 - t0:.2f} seconds!")
    print(f"Summary:")
    print(f"  Train Reals: {min(real_count, TRAIN_REAL_LIMIT)}")
    print(f"  Test Reals:  {max(0, real_count - TRAIN_REAL_LIMIT)}")
    print(f"  Train Fakes: SD15={train_fake_counts[6]}, Midjourney={train_fake_counts[4]} (Total: {sum(train_fake_counts.values())})")
    print(f"  Test Fakes:  BigGAN={test_fake_counts[2]}, GLIDE={test_fake_counts[3]} (Total: {sum(test_fake_counts.values())})")

if __name__ == "__main__":
    main()
