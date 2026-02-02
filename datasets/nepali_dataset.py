import torch
from torch.utils.data import Dataset
import os
from PIL import Image
import unicodedata
import numpy as np
from typing import List, Tuple, Dict, Optional
import json
from datasets.preprocessing import HandwrittenNepaliPreprocessor, HandwritingAugmentation

class HandwrittenNepaliDataset(Dataset):
    """Dataset for handwritten Nepali documents with segmentation-free annotation"""
    
    SPECIAL_TOKENS = {
        '<SOS>': 0,
        '<EOS>': 1,
        '<PAD>': 2,
        '<NL>': 3,    # New line
        '<NP>': 4,    # New paragraph
    }
    
    def __init__(self, 
                 image_dir: str,
                 annotation_dir: str,
                 vocab_path: Optional[str] = None,
                 max_seq_len: int = 1024,
                 height: int = 64,
                 max_width: int = 2048,
                 is_training: bool = True):
        
        self.image_dir = image_dir
        self.annotation_dir = annotation_dir
        self.max_seq_len = max_seq_len
        self.is_training = is_training
        
        # Initialize preprocessor and augmenter
        self.preprocessor = HandwrittenNepaliPreprocessor(height, max_width)
        self.augmenter = HandwritingAugmentation(is_training)
        
        # Load and validate data
        self.image_files = sorted([f for f in os.listdir(image_dir) 
                                 if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        self.annotation_files = sorted([f for f in os.listdir(annotation_dir) 
                                      if f.endswith('.txt')])
        
        if len(self.image_files) == 0:
            raise FileNotFoundError(f"No images found in {image_dir}")
        if len(self.annotation_files) == 0:
            raise FileNotFoundError(f"No annotations found in {annotation_dir}")
        
        assert len(self.image_files) == len(self.annotation_files), \
            f"Image count ({len(self.image_files)}) != Annotation count ({len(self.annotation_files)})"
        
        # Build or load vocabulary
        if vocab_path and os.path.exists(vocab_path):
            try:
                from utils.text_utils import VocabularyBuilder
                builder = VocabularyBuilder.load(vocab_path)
                self.char_to_idx = builder.char_to_idx
                self.idx_to_char = builder.idx_to_char
            except Exception as e:
                print(f"Warning: Could not load vocab with VocabularyBuilder: {e}")
                with open(vocab_path, 'r', encoding='utf-8') as f:
                    self.vocab = json.load(f)
                self.char_to_idx = self.vocab['char_to_idx']
                self.idx_to_char = {int(k): v for k, v in self.vocab['idx_to_char'].items()}
        else:
            raise FileNotFoundError(f"Vocabulary file not found: {vocab_path}")
        
        # Statistics for curriculum learning
        self.sequence_lengths = self._compute_sequence_lengths()
    
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode using NFC normalization"""
        return unicodedata.normalize('NFC', text)
    
    def _parse_annotations(self) -> List[str]:
        """Parse all annotations to build complete text corpus"""
        all_text = []
        for ann_file in self.annotation_files:
            ann_path = os.path.join(self.annotation_dir, ann_file)
            with open(ann_path, 'r', encoding='utf-8') as f:
                text = f.read().strip()
                # Replace actual line breaks with special tokens
                paragraphs = text.split('\n\n')
                for i, para in enumerate(paragraphs):
                    lines = para.split('\n')
                    normalized_lines = [self._normalize_unicode(line.strip()) 
                                      for line in lines if line.strip()]
                    if normalized_lines:
                        # Add paragraph token between paragraphs
                        if i > 0:
                            all_text.append('<NP>')
                        # Add line tokens between lines
                        for j, line in enumerate(normalized_lines):
                            if j > 0:
                                all_text.append('<NL>')
                            all_text.append(line)
        return all_text
    
    def _build_vocabulary(self) -> Tuple[Dict[str, int], Dict[int, str]]:
        """Build vocabulary from all annotations"""
        char_to_idx = self.SPECIAL_TOKENS.copy()
        idx_to_char = {v: k for k, v in self.SPECIAL_TOKENS.items()}
        
        # Nepali character ranges
        nepali_chars = []
        
        # Devanagari block (U+0900 to U+097F)
        for code_point in range(0x0900, 0x0980):
            char = chr(code_point)
            if unicodedata.category(char) != 'Cn':  # Not a control character
                nepali_chars.append(self._normalize_unicode(char))
        
        # Additional Nepali specific characters
        additional_chars = [
            '₹',  # Rupee sign
            '।',  # Devanagari danda
            '॥',  # Devanagari double danda
            '–',  # En dash
            '—',  # Em dash
            '़',  # Nukta
            'अ', 'आ', 'इ', 'ई', 'उ', 'ऊ', 'ऋ', 'ए', 'ऐ', 'ओ', 'औ', 'क', 'ख', 'ग', 'घ', 'ङ', 'च', 'छ', 'ज', 'झ', 'ञ', 'ट', 'ठ', 'ड', 'ढ', 'ण', 'त', 'थ', 'द', 'ध', 'न', 'प', 'फ', 'ब', 'भ', 'म' , 
            'य', 'र', 'ल', 'व', 'श', 'ष', 'स', 'ह', 'क्ष', 'त्र', 'ज्ञ', 'ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'े', 'ै', 'ो', 'ौ', 'ं', 'ः', '्', 'ँ', '़', '०', '१', '२', '३', '४', '५', '६', '७', '८' , '९'
        ]
        
        # Digits and punctuation
        digits_punct = [str(i) for i in range(10)] + [' ', ',', '.', ';', ':', '?', '!', '"', "'", '(', ')', '[', ']', '{', '}']
        
        all_chars = nepali_chars + additional_chars + digits_punct
        
        # Add characters to vocabulary
        current_idx = len(char_to_idx)
        for char in all_chars:
            if char not in char_to_idx:
                char_to_idx[char] = current_idx
                idx_to_char[current_idx] = char
                current_idx += 1
        
        return char_to_idx, idx_to_char
    
    def _save_vocabulary(self, vocab_path: str):
        """Save vocabulary to file"""
        vocab_data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': self.idx_to_char,
            'special_tokens': self.SPECIAL_TOKENS
        }
        with open(vocab_path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)
    
    def _compute_sequence_lengths(self) -> List[int]:
        """Compute sequence lengths for curriculum learning"""
        lengths = []
        for ann_file in self.annotation_files:
            ann_path = os.path.join(self.annotation_dir, ann_file)
            with open(ann_path, 'r', encoding='utf-8') as f:
                text = f.read()
                # Count characters (including special tokens for breaks)
                text = text.replace('\n\n', '<NP>')
                text = text.replace('\n', '<NL>')
                lengths.append(len(text))
        return lengths
    
    def _text_to_sequence(self, text: str) -> List[int]:
        """Convert text to sequence of token indices"""
        # Replace actual breaks with special tokens
        paragraphs = text.split('\n\n')
        sequence = []
        
        for i, para in enumerate(paragraphs):
            if i > 0:
                sequence.append(self.char_to_idx['<NP>'])
            
            lines = para.split('\n')
            for j, line in enumerate(lines):
                if j > 0:
                    sequence.append(self.char_to_idx['<NL>'])
                
                normalized_line = self._normalize_unicode(line.strip())
                for char in normalized_line:
                    if char in self.char_to_idx:
                        sequence.append(self.char_to_idx[char])
                    else:
                        # Replace unknown characters with space
                        sequence.append(self.char_to_idx[' '])
        
        # Add SOS and EOS tokens
        sequence = [self.char_to_idx['<SOS>']] + sequence + [self.char_to_idx['<EOS>']]
        
        return sequence
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Load image
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        image_np = np.array(image)
        
        # Preprocess image
        processed_image = self.preprocessor.preprocess(image_np)
        
        # Apply augmentations
        image_tensor = self.augmenter(processed_image)
        
        # Load and process annotation
        ann_path = os.path.join(self.annotation_dir, self.annotation_files[idx])
        with open(ann_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        
        # Convert text to sequence
        sequence = self._text_to_sequence(text)
        
        # Pad sequence if necessary
        if len(sequence) < self.max_seq_len:
            pad_len = self.max_seq_len - len(sequence)
            sequence = sequence + [self.char_to_idx['<PAD>']] * pad_len
        else:
            sequence = sequence[:self.max_seq_len]
        
        # Create attention mask
        attention_mask = torch.ones(self.max_seq_len)
        attention_mask[len(sequence):] = 0
        
        return {
            'image': image_tensor,
            'sequence': torch.tensor(sequence, dtype=torch.long),
            'attention_mask': attention_mask,
            'image_name': self.image_files[idx]
        }