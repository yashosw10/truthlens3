import os
import argparse
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="Download GenImage dataset from Hugging Face")
    parser.add_argument(
        "--dataset", 
        type=str, 
        default="TheKernel01/Tiny-GenImage", 
        help="Hugging Face dataset repository name"
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default=r"e:\truthlens3\datasets\raw\genimage", 
        help="Output directory to save the raw images"
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset
        from tqdm import tqdm
    except ImportError:
        print("Required libraries missing. Please install them first:")
        print("pip install datasets huggingface_hub tqdm pillow")
        return

    output_base = Path(args.output_dir)
    print(f"Downloading dataset '{args.dataset}' from Hugging Face...")
    print("This may take some time depending on your internet connection.")
    
    # Download the dataset using the huggingface datasets library
    dataset = load_dataset(args.dataset)
    
    # Process each split (usually 'train', 'validation', 'test')
    for split in dataset.keys():
        print(f"\nProcessing split: {split}")
        split_data = dataset[split]
        
        for i, item in enumerate(tqdm(split_data, desc=f"Saving {split} images")):
            img = item['image']
            label = item['label']
            
            # Map label to directory name 
            # In GenImage, typically 0 = real, 1 = ai_generated
            label_name = "ai_generated" if label == 1 else "real"
            
            # Create target directory (e.g., raw/genimage/train/real)
            save_dir = output_base / split / label_name
            save_dir.mkdir(parents=True, exist_ok=True)
            
            # Convert to RGB if necessary (e.g., if grayscale or RGBA)
            if img.mode != "RGB":
                img = img.convert("RGB")
                
            img_path = save_dir / f"{split}_{label_name}_{i:06d}.jpg"
            img.save(img_path, format="JPEG", quality=95)

    print(f"\nSuccess! Dataset downloaded and organized at: {output_base}")

if __name__ == "__main__":
    main()
