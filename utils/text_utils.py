import unicodedata
import re
from typing import List, Dict, Set, Tuple, Optional
import json
import numpy as np

class NepaliTextProcessor:
    """Text processing utilities for Nepali Devanagari script"""
    
    # Nepali character categories
    VOWELS = {
        'अ', 'आ', 'इ', 'ई', 'उ', 'ऊ', 'ऋ', 'ए', 'ऐ', 'ओ', 'औ'
    }
    
    CONSONANTS = {
        'क', 'ख', 'ग', 'घ', 'ङ',
        'च', 'छ', 'ज', 'झ', 'ञ',
        'ट', 'ठ', 'ड', 'ढ', 'ण',
        'त', 'थ', 'द', 'ध', 'न',
        'प', 'फ', 'ब', 'भ', 'म',
        'य', 'र', 'ल', 'व', 'श',
        'ष', 'स', 'ह'
    }
    
    CONJUNCTS = {
        'क्ष', 'त्र', 'ज्ञ'
    }
    
    MATRAS = {
        'ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'े', 'ै', 'ो', 'ौ',
        'ं', 'ः', 'ँ', '़'
    }
    
    DIGITS = {str(i) for i in range(10)}
    
    PUNCTUATION = {
        '।', '॥', ',', '.', ';', ':', '?', '!', '"', "'",
        '(', ')', '[', ']', '{', '}', '-', '–', '—'
    }
    
    SPECIAL_TOKENS = {
        '<SOS>', '<EOS>', '<PAD>', '<NL>', '<NP>'
    }
    
    def __init__(self):
        # Combine all valid Nepali characters
        self.all_chars = (
            self.VOWELS | self.CONSONANTS | self.CONJUNCTS |
            self.MATRAS | self.DIGITS | self.PUNCTUATION |
            {' '}  # Add space
        )
    
    def normalize_text(self, text: str) -> str:
        """Normalize Nepali text using NFC normalization"""
        # Remove extra whitespace
        text = ' '.join(text.split())
        
        # Normalize Unicode
        text = unicodedata.normalize('NFC', text)
        
        # Replace special quotes and dashes
        replacements = {
            '“': '"',
            '”': '"',
            '‘': "'",
            '’': "'",
            '…': '...',
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text
    
    def is_nepali_character(self, char: str) -> bool:
        """Check if character is valid Nepali character"""
        return char in self.all_chars
    
    def get_character_type(self, char: str) -> str:
        """Get the type of Nepali character"""
        if char in self.VOWELS:
            return 'vowel'
        elif char in self.CONSONANTS:
            return 'consonant'
        elif char in self.CONJUNCTS:
            return 'conjunct'
        elif char in self.MATRAS:
            return 'matra'
        elif char in self.DIGITS:
            return 'digit'
        elif char in self.PUNCTUATION:
            return 'punctuation'
        elif char == ' ':
            return 'space'
        elif char in self.SPECIAL_TOKENS:
            return 'special'
        else:
            return 'unknown'
    
    def split_nepali_words(self, text: str) -> List[str]:
        """Split Nepali text into words (handling matras correctly)"""
        words = []
        current_word = []
        
        for char in text:
            char_type = self.get_character_type(char)
            
            if char_type == 'space' or char_type == 'punctuation':
                if current_word:
                    words.append(''.join(current_word))
                    current_word = []
                if char_type == 'punctuation' and char != ' ':
                    words.append(char)
            elif char_type == 'matra' and current_word:
                # Matra attaches to previous character
                current_word[-1] = current_word[-1] + char
            else:
                current_word.append(char)
        
        if current_word:
            words.append(''.join(current_word))
        
        return words
    
    def count_statistics(self, text: str) -> Dict[str, int]:
        """Count various statistics about Nepali text"""
        stats = {
            'total_chars': 0,
            'nepali_chars': 0,
            'vowels': 0,
            'consonants': 0,
            'conjuncts': 0,
            'matras': 0,
            'digits': 0,
            'punctuation': 0,
            'spaces': 0,
            'unknown_chars': 0,
            'words': 0,
            'sentences': 0,
        }
        
        # Split into sentences (rough approximation)
        sentences = re.split(r'[।॥?!]', text)
        stats['sentences'] = len([s for s in sentences if s.strip()])
        
        # Count characters
        for char in text:
            stats['total_chars'] += 1
            
            char_type = self.get_character_type(char)
            
            if char_type == 'vowel':
                stats['vowels'] += 1
                stats['nepali_chars'] += 1
            elif char_type == 'consonant':
                stats['consonants'] += 1
                stats['nepali_chars'] += 1
            elif char_type == 'conjunct':
                stats['conjuncts'] += 1
                stats['nepali_chars'] += 1
            elif char_type == 'matra':
                stats['matras'] += 1
                stats['nepali_chars'] += 1
            elif char_type == 'digit':
                stats['digits'] += 1
            elif char_type == 'punctuation':
                stats['punctuation'] += 1
            elif char_type == 'space':
                stats['spaces'] += 1
            elif char_type == 'special':
                pass  # Don't count special tokens
            else:
                stats['unknown_chars'] += 1
        
        # Count words
        words = self.split_nepali_words(text)
        stats['words'] = len(words)
        
        return stats
    
    def extract_vocabulary(self, texts: List[str]) -> Set[str]:
        """Extract vocabulary from list of texts"""
        vocab = set()
        
        for text in texts:
            text = self.normalize_text(text)
            for char in text:
                if self.is_nepali_character(char) or char == ' ':
                    vocab.add(char)
        
        # Add special tokens
        vocab.update(self.SPECIAL_TOKENS)
        
        return vocab
    
    def create_character_frequency(self, texts: List[str]) -> Dict[str, int]:
        """Create character frequency distribution"""
        freq = {}
        
        for text in texts:
            text = self.normalize_text(text)
            for char in text:
                if char in freq:
                    freq[char] += 1
                else:
                    freq[char] = 1
        
        return dict(sorted(freq.items(), key=lambda x: x[1], reverse=True))
    
    def validate_text(self, text: str, 
                     allow_unknown: bool = False) -> Tuple[bool, List[str]]:
        """Validate Nepali text and return issues"""
        issues = []
        
        for i, char in enumerate(text):
            char_type = self.get_character_type(char)
            
            if char_type == 'unknown' and not allow_unknown:
                # Check if it's a combined character (matra + consonant)
                if i > 0 and unicodedata.combining(ord(char)):
                    # This is a combining character, check if previous is valid
                    prev_type = self.get_character_type(text[i-1])
                    if prev_type not in ['consonant', 'vowel']:
                        issues.append(f"Position {i}: Invalid combining character '{char}' "
                                    f"after '{text[i-1]}'")
                else:
                    issues.append(f"Position {i}: Unknown character '{char}' (U+{ord(char):04X})")
        
        return len(issues) == 0, issues
    
    def repair_text(self, text: str, 
                   replace_unknown: bool = True,
                   replacement_char: str = ' ') -> str:
        """Repair text by fixing common issues"""
        text = self.normalize_text(text)
        
        if not replace_unknown:
            return text
        
        # Replace unknown characters
        repaired_chars = []
        for char in text:
            if self.is_nepali_character(char) or char in self.SPECIAL_TOKENS:
                repaired_chars.append(char)
            else:
                repaired_chars.append(replacement_char)
        
        return ''.join(repaired_chars)

class UnicodeConverter:
    """Utilities for Unicode conversion and handling"""
    
    @staticmethod
    def to_unicode_escape(text: str) -> str:
        """Convert text to Unicode escape sequences"""
        return text.encode('unicode_escape').decode('ascii')
    
    @staticmethod
    def from_unicode_escape(escaped_text: str) -> str:
        """Convert Unicode escape sequences back to text"""
        return escaped_text.encode('ascii').decode('unicode_escape')
    
    @staticmethod
    def get_unicode_info(char: str) -> Dict:
        """Get Unicode information for a character"""
        return {
            'character': char,
            'code_point': f'U+{ord(char):04X}',
            'name': unicodedata.name(char, 'UNKNOWN'),
            'category': unicodedata.category(char),
            'combining': unicodedata.combining(char),
            'is_printable': char.isprintable(),
            'is_space': char.isspace(),
            'is_digit': char.isdigit(),
            'is_alpha': char.isalpha(),
        }
    
    @staticmethod
    def find_similar_chars(target_char: str, 
                          all_chars: Set[str]) -> List[Tuple[str, float]]:
        """Find characters visually similar to target character"""
        # Simple similarity based on Unicode block and shape
        target_code = ord(target_char)
        target_block = target_code // 0x100 * 0x100
        
        similar = []
        for char in all_chars:
            if char == target_char:
                continue
            
            char_code = ord(char)
            char_block = char_code // 0x100 * 0x100
            
            # Same Unicode block
            if target_block == char_block:
                # Similar code points might be visually similar
                similarity = 1.0 / (abs(target_code - char_code) + 1)
                similar.append((char, similarity))
        
        # Sort by similarity
        similar.sort(key=lambda x: x[1], reverse=True)
        
        return similar[:10]

class VocabularyBuilder:
    """Build and manage vocabulary for Nepali OCR"""
    
    def __init__(self):
        self.char_to_idx = {}
        self.idx_to_char = {}
        self.special_tokens = {}
        
        # Initialize with special tokens
        self._init_special_tokens()
    
    def _init_special_tokens(self):
        """Initialize special tokens"""
        special_tokens = [
            ('<SOS>', 0),   # Start of sequence
            ('<EOS>', 1),   # End of sequence
            ('<PAD>', 2),   # Padding
            ('<NL>', 3),    # New line
            ('<NP>', 4),    # New paragraph
        ]
        
        self.special_tokens = {token: idx for token, idx in special_tokens}
        
        for token, idx in special_tokens:
            self.char_to_idx[token] = idx
            self.idx_to_char[idx] = token
    
    def build_from_texts(self, texts: List[str], 
                        processor: NepaliTextProcessor) -> Tuple[Dict, Dict]:
        """Build vocabulary from list of texts"""
        current_idx = len(self.special_tokens)
        
        for text in texts:
            text = processor.normalize_text(text)
            
            for char in text:
                if (char not in self.char_to_idx and 
                    processor.is_nepali_character(char)):
                    
                    self.char_to_idx[char] = current_idx
                    self.idx_to_char[current_idx] = char
                    current_idx += 1
        
        return self.char_to_idx, self.idx_to_char
    
    def save(self, path: str):
        """Save vocabulary to file"""
        vocab_data = {
            'char_to_idx': self.char_to_idx,
            'idx_to_char': {str(k): v for k, v in self.idx_to_char.items()},
            'special_tokens': self.special_tokens,
            'size': len(self.char_to_idx)
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(vocab_data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load vocabulary from file"""
        with open(path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
        
        builder = cls()
        
        # Update vocabulary
        builder.char_to_idx = vocab_data['char_to_idx']
        
        # Convert string keys back to integers for idx_to_char
        idx_to_char = {}
        for k, v in vocab_data['idx_to_char'].items():
            idx_to_char[int(k)] = v
        builder.idx_to_char = idx_to_char
        
        builder.special_tokens = vocab_data['special_tokens']
        
        return builder
    
    def encode_text(self, text: str, 
                   max_length: Optional[int] = None,
                   add_special_tokens: bool = True) -> List[int]:
        """Encode text to sequence of token indices"""
        sequence = []
        
        if add_special_tokens:
            sequence.append(self.special_tokens['<SOS>'])
        
        for char in text:
            if char in self.char_to_idx:
                sequence.append(self.char_to_idx[char])
            else:
                # Unknown character, use space
                sequence.append(self.char_to_idx.get(' ', 2))
        
        if add_special_tokens:
            sequence.append(self.special_tokens['<EOS>'])
        
        # Pad if max_length specified
        if max_length is not None:
            if len(sequence) < max_length:
                sequence += [self.special_tokens['<PAD>']] * (max_length - len(sequence))
            else:
                sequence = sequence[:max_length]
        
        return sequence
    
    def decode_sequence(self, sequence: List[int],
                       remove_special_tokens: bool = True) -> str:
        """Decode sequence of token indices to text"""
        text_chars = []
        
        for idx in sequence:
            if idx in self.idx_to_char:
                char = self.idx_to_char[idx]
                
                if remove_special_tokens and char in self.special_tokens:
                    # Replace special tokens
                    if char == '<NL>':
                        text_chars.append('\n')
                    elif char == '<NP>':
                        text_chars.append('\n\n')
                    # Skip other special tokens
                    continue
                
                text_chars.append(char)
            else:
                # Unknown index
                text_chars.append('?')
        
        return ''.join(text_chars)
    
    def get_stats(self) -> Dict:
        """Get vocabulary statistics"""
        nepali_processor = NepaliTextProcessor()
        
        nepali_chars = 0
        special_chars = 0
        other_chars = 0
        
        for char in self.char_to_idx.keys():
            if char in self.special_tokens:
                special_chars += 1
            elif nepali_processor.is_nepali_character(char):
                nepali_chars += 1
            else:
                other_chars += 1
        
        return {
            'total_size': len(self.char_to_idx),
            'nepali_chars': nepali_chars,
            'special_chars': special_chars,
            'other_chars': other_chars,
            'vowels': len([c for c in self.char_to_idx 
                          if nepali_processor.get_character_type(c) == 'vowel']),
            'consonants': len([c for c in self.char_to_idx 
                             if nepali_processor.get_character_type(c) == 'consonant']),
            'matras': len([c for c in self.char_to_idx 
                          if nepali_processor.get_character_type(c) == 'matra']),
            'conjuncts': len([c for c in self.char_to_idx 
                            if nepali_processor.get_character_type(c) == 'conjunct']),
            'digits': len([c for c in self.char_to_idx 
                          if nepali_processor.get_character_type(c) == 'digit']),
        }