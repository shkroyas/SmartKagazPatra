#!/usr/bin/env python3
"""
Script to prepare and organize Nepali handwritten dataset
"""

import os
import shutil
import random
from pathlib import Path
from typing import List, Tuple
import argparse

def split_dataset(data_dir: str,
                  output_dir: str = "dataset",
                  image_extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp'],
                  train_ratio: float = 0.8,
                  val_ratio: float = 0.1,
                  test_ratio: float = 0.1,
                  random_seed: int = 42):
    """
    Split dataset into train/val/test sets
    
    Args:
        data_dir: Directory containing Images/ and Annotations/ subdirectories
        image_extensions: List of valid image extensions
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        random_seed: Random seed for reproducibility
    """
    
    random.seed(random_seed)
    
    # Paths to your original data
    images_dir = Path(data_dir) / "Images"
    annotations_dir = Path(data_dir) / "Annotations"
    
    # Paths for organized data
    project_dir = Path(output_dir)
    
    # Check if source directories exist
    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annotations_dir.exists():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")
    
    # Get all image files
    image_files = []
    for ext in image_extensions:
        image_files.extend(list(images_dir.glob(f"*{ext}")))
        image_files.extend(list(images_dir.glob(f"*{ext.upper()}")))
    
    print(f"Found {len(image_files)} image files")
    
    # Verify corresponding annotation files exist
    valid_pairs = []
    for img_path in image_files:
        # Get annotation file name (same basename, .txt extension)
        ann_name = img_path.stem + ".txt"
        ann_path = annotations_dir / ann_name
        
        if ann_path.exists():
            valid_pairs.append((img_path, ann_path))
        else:
            print(f"Warning: No annotation found for {img_path.name}")
    
    print(f"Found {len(valid_pairs)} valid image-annotation pairs")
    
    # Shuffle pairs
    random.shuffle(valid_pairs)
    
    # Calculate split sizes
    total_pairs = len(valid_pairs)
    train_size = int(total_pairs * train_ratio)
    val_size = int(total_pairs * val_ratio)
    test_size = total_pairs - train_size - val_size
    
    print(f"\nSplitting {total_pairs} pairs:")
    print(f"  Train: {train_size} pairs ({train_ratio*100:.1f}%)")
    print(f"  Val: {val_size} pairs ({val_ratio*100:.1f}%)")
    print(f"  Test: {test_size} pairs ({test_ratio*100:.1f}%)")
    
    # Split pairs
    train_pairs = valid_pairs[:train_size]
    val_pairs = valid_pairs[train_size:train_size + val_size]
    test_pairs = valid_pairs[train_size + val_size:]
    
    # Function to copy files
    def copy_files(pairs: List[Tuple[Path, Path]], split: str):
        split_images_dir = project_dir / split / "Images"
        split_ann_dir = project_dir / split / "Annotations"
        
        split_images_dir.mkdir(parents=True, exist_ok=True)
        split_ann_dir.mkdir(parents=True, exist_ok=True)
        
        for img_path, ann_path in pairs:
            # Copy image
            shutil.copy2(img_path, split_images_dir / img_path.name)
            
            # Copy annotation
            shutil.copy2(ann_path, split_ann_dir / ann_path.name)
        
        print(f"Copied {len(pairs)} pairs to {split}")
    
    # Copy files to respective directories
    copy_files(train_pairs, "train")
    copy_files(val_pairs, "val")
    copy_files(test_pairs, "test")
    
    # Print statistics for each split
    print("\n" + "="*50)
    print("DATASET STATISTICS")
    print("="*50)
    
    for split in ["train", "val", "test"]:
        split_images_dir = project_dir / split / "Images"
        image_count = len(list(split_images_dir.glob("*")))
        
        split_ann_dir = project_dir / split / "Annotations"
        ann_count = len(list(split_ann_dir.glob("*.txt")))
        
        print(f"\n{split.upper()} SET:")
        print(f"  Images: {image_count}")
        print(f"  Annotations: {ann_count}")
        
        if image_count != ann_count:
            print(f"  ⚠️  WARNING: Mismatch in image/annotation counts!")
    
    return total_pairs

def validate_dataset_format(base_dir: str = "dataset"):
    """Validate the format of annotation files"""
    
    print("\n" + "="*50)
    print("VALIDATING ANNOTATION FILES")
    print("="*50)
    
    from utils.text_utils import NepaliTextProcessor
    processor = NepaliTextProcessor()
    
    issues_found = False
    
    for split in ["train", "val", "test"]:
        ann_dir = Path(base_dir) / split / "Annotations"
        
        if not ann_dir.exists():
            continue
        
        print(f"\nValidating {split} annotations...")
        
        for ann_file in ann_dir.glob("*.txt"):
            try:
                with open(ann_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                
                # Basic validation
                if not content:
                    print(f"  ⚠️  Empty file: {ann_file.name}")
                    issues_found = True
                
                # Validate Nepali characters
                is_valid, errors = processor.validate_text(content, allow_unknown=False)
                if not is_valid:
                    print(f"  ⚠️  Invalid characters in {ann_file.name}:")
                    for error in errors[:3]:  # Show first 3 errors
                        print(f"    {error}")
                    issues_found = True
                    
            except UnicodeDecodeError:
                print(f"  ❌ Encoding issue in {ann_file.name}")
                issues_found = True
            except Exception as e:
                print(f"  ❌ Error reading {ann_file.name}: {e}")
                issues_found = True
    
    if not issues_found:
        print("\n✅ All annotation files are valid!")
    else:
        print("\n⚠️  Some issues found. Please check the warnings above.")
    
    return not issues_found

def analyze_dataset(base_dir: str = "dataset"):
    """Analyze dataset statistics"""
    
    print("\n" + "="*50)
    print("DATASET ANALYSIS")
    print("="*50)
    
    from utils.text_utils import NepaliTextProcessor
    processor = NepaliTextProcessor()
    
    all_text = []
    
    for split in ["train", "val", "test"]:
        ann_dir = Path(base_dir) / split / "Annotations"
        
        if not ann_dir.exists():
            continue
        
        split_text = []
        
        for ann_file in ann_dir.glob("*.txt"):
            with open(ann_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                split_text.append(content)
                all_text.append(content)
        
        # Analyze split
        print(f"\n{split.upper()} SET ANALYSIS:")
        
        if split_text:
            # Calculate statistics
            total_chars = sum(len(text) for text in split_text)
            total_words = sum(len(text.split()) for text in split_text)
            avg_chars = total_chars / len(split_text)
            avg_words = total_words / len(split_text)
            
            print(f"  Documents: {len(split_text)}")
            print(f"  Total characters: {total_chars}")
            print(f"  Total words: {total_words}")
            print(f"  Avg characters per document: {avg_chars:.1f}")
            print(f"  Avg words per document: {avg_words:.1f}")
            
            # Character statistics
            char_stats = processor.count_statistics(' '.join(split_text))
            print(f"  Nepali characters: {char_stats['nepali_chars']}")
            print(f"  Vowels: {char_stats['vowels']}")
            print(f"  Consonants: {char_stats['consonants']}")
            print(f"  Matras: {char_stats['matras']}")
            print(f"  Conjuncts: {char_stats['conjuncts']}")
    
    # Overall analysis
    if all_text:
        print("\n" + "="*50)
        print("OVERALL DATASET STATISTICS")
        print("="*50)
        
        # Vocabulary analysis
        vocab = processor.extract_vocabulary(all_text)
        print(f"Total unique characters: {len(vocab)}")
        
        # Character frequency
        freq = processor.create_character_frequency(all_text)
        print("\nTop 20 most frequent characters:")
        for char, count in list(freq.items())[:20]:
            char_type = processor.get_character_type(char)
            char_name = char if char != ' ' else '[SPACE]'
            print(f"  '{char_name}' ({char_type}): {count:,}")
    
    return len(all_text)

def main():
    """Main function to prepare dataset"""

    parser = argparse.ArgumentParser(description="Prepare and split Nepali handwritten dataset")
    parser.add_argument("--source_dir", required=True,
                        help="Path containing source Images/ and Annotations/ folders")
    parser.add_argument("--output_dir", default="dataset",
                        help="Output dataset root (default: dataset)")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("="*60)
    print("NEPALI HANDWRITTEN OCR - DATASET PREPARATION")
    print("="*60)

    try:
        # Step 1: Split dataset
        print("\n1. SPLITTING DATASET...")
        total_pairs = split_dataset(
            data_dir=args.source_dir,
            output_dir=args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            random_seed=args.seed,
        )

        if total_pairs == 0:
            print("❌ No data found. Please check your data directory.")
            return

        # Step 2: Validate format
        print("\n2. VALIDATING ANNOTATION FORMAT...")
        validation_passed = validate_dataset_format(args.output_dir)

        if not validation_passed:
            print("\n⚠️  Validation failed. Please fix annotation files before proceeding.")
            response = input("Continue anyway? (y/n): ")
            if response.lower() != 'y':
                return

        # Step 3: Analyze dataset
        print("\n3. ANALYZING DATASET...")
        _ = analyze_dataset(args.output_dir)

        print("\n" + "="*60)
        print("DATASET PREPARATION COMPLETE! ✅")
        print("="*60)
        print(f"\nNext steps:")
        print(f"1. Dataset organized in '{args.output_dir}/' directory")
        print(f"2. Run: python datasets/build_vocabulary.py")
        print(f"3. Run: python train.py --data_dir ./{args.output_dir}")

    except Exception as e:
        print(f"\n❌ Error during dataset preparation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()