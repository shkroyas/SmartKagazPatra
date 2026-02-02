#!/usr/bin/env python3
"""
Build vocabulary from dataset
"""

import os
import json
from pathlib import Path
from utils.text_utils import VocabularyBuilder, NepaliTextProcessor

def build_vocabulary(data_dir: str = "dataset", 
                    vocab_path: str = "vocab.json"):
    """Build vocabulary from all annotations"""
    
    print("="*50)
    print("BUILDING VOCABULARY")
    print("="*50)
    
    processor = NepaliTextProcessor()
    builder = VocabularyBuilder()
    
    # Collect all text from all splits
    all_texts = []
    
    for split in ["train", "val", "test"]:
        ann_dir = Path(data_dir) / split / "Annotations"
        
        if not ann_dir.exists():
            print(f"Warning: {ann_dir} not found, skipping...")
            continue
        
        print(f"Processing {split} annotations...")
        
        txt_files = list(ann_dir.glob("*.txt"))
        print(f"  Found {len(txt_files)} annotation files")
        
        for i, ann_file in enumerate(txt_files):
            try:
                with open(ann_file, 'r', encoding='utf-8') as f:
                    text = f.read().strip()
                    if text:  # Only add non-empty text
                        all_texts.append(text)
            except Exception as e:
                print(f"  Error reading {ann_file}: {e}")
        
        print(f"  Added {len(txt_files)} texts from {split}")
    
    if not all_texts:
        print("❌ No text data found!")
        return None
    
    print(f"\nTotal texts collected: {len(all_texts)}")
    
    # Build vocabulary
    print("\nBuilding vocabulary...")
    char_to_idx, idx_to_char = builder.build_from_texts(all_texts, processor)
    
    # Save vocabulary
    builder.save(vocab_path)
    
    # Get statistics
    stats = builder.get_stats()
    
    print("\n" + "="*50)
    print("VOCABULARY STATISTICS")
    print("="*50)
    print(f"Total tokens: {stats['total_size']}")
    print(f"Nepali characters: {stats['nepali_chars']}")
    print(f"Vowels: {stats['vowels']}")
    print(f"Consonants: {stats['consonants']}")
    print(f"Matras: {stats['matras']}")
    print(f"Conjuncts: {stats['conjuncts']}")
    print(f"Digits: {stats['digits']}")
    print(f"Special tokens: {stats['special_chars']}")
    print(f"Other characters: {stats['other_chars']}")
    
    print(f"\nVocabulary saved to: {vocab_path}")
    
    # Show sample of vocabulary
    print("\nSample of vocabulary:")
    print("-" * 40)
    print(f"{'Token':<10} {'Index':<10} {'Type':<15}")
    print("-" * 40)
    
    # Show special tokens
    for token, idx in builder.special_tokens.items():
        print(f"{token:<10} {idx:<10} {'special':<15}")
    
    # Show first 20 Nepali characters
    nepali_chars = [(char, idx) for char, idx in char_to_idx.items() 
                   if char not in builder.special_tokens]
    
    for char, idx in nepali_chars[:20]:
        char_type = processor.get_character_type(char)
        print(f"{char:<10} {idx:<10} {char_type:<15}")
    
    if len(nepali_chars) > 20:
        print(f"... and {len(nepali_chars) - 20} more characters")
    
    return builder

def test_vocabulary_encoding(builder: VocabularyBuilder):
    """Test vocabulary encoding/decoding"""
    
    print("\n" + "="*50)
    print("TESTING VOCABULARY ENCODING")
    print("="*50)
    
    test_texts = [
        "नमस्ते विश्व",  # Hello World in Nepali
        "म नेपाली हुँ",  # I am Nepali
        "१ २ ३ ४ ५",     # Numbers
        "क ख ग घ ङ",     # Consonants
    ]
    
    for text in test_texts:
        print(f"\nOriginal text: {text}")
        
        # Encode
        encoded = builder.encode_text(text, add_special_tokens=True)
        print(f"Encoded: {encoded[:20]}... (length: {len(encoded)})")
        
        # Decode
        decoded = builder.decode_sequence(encoded, remove_special_tokens=True)
        print(f"Decoded: {decoded}")
        
        # Verify
        if text == decoded:
            print("✅ Encoding/decoding successful")
        else:
            print(f"⚠️  Mismatch: '{text}' vs '{decoded}'")

def main():
    """Main function to build vocabulary"""
    
    data_dir = "dataset"
    vocab_path = "vocab.json"
    
    # Build vocabulary
    builder = build_vocabulary(data_dir, vocab_path)
    
    if builder:
        # Test encoding/decoding
        test_vocabulary_encoding(builder)
        
        print("\n" + "="*50)
        print("VOCABULARY BUILDING COMPLETE! ✅")
        print("="*50)
        print("\nNext steps:")
        print("1. Vocabulary saved to vocab.json")
        print("2. Now you can train the model:")
        print("   python train.py --data_dir ./dataset --vocab_path vocab.json")

if __name__ == "__main__":
    main()