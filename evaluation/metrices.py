from typing import List, Dict, Tuple, Optional, Union
from collections import Counter
import unicodedata
import torch
import numpy as np
import editdistance

class NepaliOCR_Metrics:
    """Comprehensive metrics for Nepali Handwritten OCR evaluation"""
    
    def __init__(self, 
                 idx_to_char: Dict[int, str],
                 char_to_idx: Dict[str, int]):
        
        self.idx_to_char = {int(k): v for k, v in idx_to_char.items()}
        self.char_to_idx = char_to_idx
        
        # Special tokens to ignore in metrics
        self.ignore_tokens = {'<SOS>', '<EOS>', '<PAD>'}
        self.line_token = '<NL>'
        self.paragraph_token = '<NP>'
        
        # Reset all metrics
        self.reset()
    
    def reset(self):
        """Reset all metrics"""
        # Character-level metrics
        self.total_chars = 0
        self.correct_chars = 0
        
        # Word-level metrics
        self.total_words = 0
        self.correct_words = 0
        
        # Sequence-level metrics
        self.total_sequences = 0
        self.correct_sequences = 0
        
        # Paragraph-level metrics
        self.total_paragraphs = 0
        self.correct_paragraphs = 0
        
        # Error tracking
        self.insertions = 0
        self.deletions = 0
        self.substitutions = 0
        
        # Per-character statistics
        self.char_counts = Counter()
        self.char_errors = Counter()
        
        # Confusions tracking
        self.confusions = Counter()
        
        # Special token handling
        self.line_break_errors = 0
        self.paragraph_break_errors = 0
        self.total_line_breaks = 0
        self.total_paragraph_breaks = 0
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode text"""
        return unicodedata.normalize('NFC', text)
    
    def _sequence_to_text(self, sequence: List[int], 
                         include_special: bool = False) -> str:
        """Convert token sequence to text"""
        text = []
        
        for idx in sequence:
            if idx in self.idx_to_char:
                char = self.idx_to_char[idx]
                
                if not include_special and char in self.ignore_tokens:
                    continue
                
                if char == self.line_token:
                    text.append('\n')
                elif char == self.paragraph_token:
                    text.append('\n\n')
                elif char not in self.ignore_tokens:
                    text.append(char)
        
        return ''.join(text)
    
    def _text_to_words(self, text: str) -> List[str]:
        """Split text into words (Nepali-specific)"""
        # Nepali word boundaries: space, line break, paragraph break
        words = []
        current_word = []
        
        for char in text:
            if char in [' ', '\n', '\t'] or unicodedata.category(char).startswith('Z'):
                if current_word:
                    words.append(''.join(current_word))
                    current_word = []
            else:
                current_word.append(char)
        
        if current_word:
            words.append(''.join(current_word))
        
        return words
    
    def _text_to_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs"""
        paragraphs = text.split('\n\n')
        return [p.strip() for p in paragraphs if p.strip()]
    
    def _compute_edit_distance_ops(self, pred_seq: List[int], 
                                 target_seq: List[int]) -> Dict[str, int]:
        """Compute edit distance operations between sequences"""
        # Convert sequences to strings for edit distance
        pred_text = self._sequence_to_text(pred_seq, include_special=False)
        target_text = self._sequence_to_text(target_seq, include_special=False)
        
        # Convert to lists of characters
        pred_chars = list(pred_text)
        target_chars = list(target_text)
        
        # Dynamic programming for edit distance with operation tracking
        n = len(target_chars)
        m = len(pred_chars)
        
        # DP tables for distances and operation counts
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        ins = [[0] * (m + 1) for _ in range(n + 1)]
        dels = [[0] * (m + 1) for _ in range(n + 1)]
        subs = [[0] * (m + 1) for _ in range(n + 1)]
        
        # Initialize
        for i in range(n + 1):
            dp[i][0] = i
            dels[i][0] = i
            ins[i][0] = 0
            subs[i][0] = 0
        
        for j in range(m + 1):
            dp[0][j] = j
            ins[0][j] = j
            dels[0][j] = 0
            subs[0][j] = 0
        
        # Fill DP tables
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if target_chars[i-1] == pred_chars[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                    ins[i][j] = ins[i-1][j-1]
                    dels[i][j] = dels[i-1][j-1]
                    subs[i][j] = subs[i-1][j-1]
                else:
                    # Consider three operations
                    del_cost = dp[i-1][j] + 1
                    ins_cost = dp[i][j-1] + 1
                    sub_cost = dp[i-1][j-1] + 1
                    
                    dp[i][j] = min(del_cost, ins_cost, sub_cost)
                    
                    if dp[i][j] == del_cost:
                        dels[i][j] = dels[i-1][j] + 1
                        ins[i][j] = ins[i-1][j]
                        subs[i][j] = subs[i-1][j]
                    elif dp[i][j] == ins_cost:
                        ins[i][j] = ins[i][j-1] + 1
                        dels[i][j] = dels[i][j-1]
                        subs[i][j] = subs[i][j-1]
                    else:  # sub_cost
                        subs[i][j] = subs[i-1][j-1] + 1
                        ins[i][j] = ins[i-1][j-1]
                        dels[i][j] = dels[i-1][j-1]
        
        return {
            'insertions': ins[n][m],
            'deletions': dels[n][m],
            'substitutions': subs[n][m],
            'total_errors': dp[n][m]
        }
    
    def update(self, 
               predictions: torch.Tensor, 
               targets: torch.Tensor,
               seq_mask: Optional[torch.Tensor] = None):
        """Update metrics with batch of predictions and targets"""
        
        batch_size = predictions.shape[0]
        
        for i in range(batch_size):
            # Get sequences for this sample
            pred_seq = predictions[i].cpu().numpy().tolist()
            target_seq = targets[i].cpu().numpy().tolist()
            
            # Apply mask if provided
            if seq_mask is not None:
                mask = seq_mask[i].cpu().numpy()
                pred_seq = [p for p, m in zip(pred_seq, mask) if m]
                target_seq = [t for t, m in zip(target_seq, mask) if m]
            
            # Remove special tokens for character-level metrics
            pred_chars = []
            target_chars = []
            
            for idx in pred_seq:
                if idx in self.idx_to_char:
                    char = self.idx_to_char[idx]
                    if char not in self.ignore_tokens:
                        pred_chars.append((idx, char))
            
            for idx in target_seq:
                if idx in self.idx_to_char:
                    char = self.idx_to_char[idx]
                    if char not in self.ignore_tokens:
                        target_chars.append((idx, char))
            
            # Update character-level metrics
            char_pairs = list(zip(pred_chars, target_chars))
            if len(pred_chars) != len(target_chars):
                # Padding with None for mismatched lengths
                max_len = max(len(pred_chars), len(target_chars))
                char_pairs = list(zip(
                    pred_chars + [(None, None)] * (max_len - len(pred_chars)),
                    target_chars + [(None, None)] * (max_len - len(target_chars))
                ))
            
            for (pred_idx, pred_char), (target_idx, target_char) in char_pairs:
                if pred_char is None or target_char is None:
                    continue
                
                self.total_chars += 1
                self.char_counts[target_char] += 1
                
                if pred_char == target_char:
                    self.correct_chars += 1
                else:
                    self.char_errors[target_char] += 1
                    
                    # Track confusions
                    confusion_key = f"{target_char}->{pred_char}"
                    self.confusions[confusion_key] += 1
            
            # Convert to text for higher-level metrics
            pred_text = self._sequence_to_text(pred_seq)
            target_text = self._sequence_to_text(target_seq)
            
            # Word-level metrics
            pred_words = self._text_to_words(pred_text)
            target_words = self._text_to_words(target_text)
            
            self.total_words += len(target_words)
            
            # Word accuracy (exact match)
            min_words = min(len(pred_words), len(target_words))
            for j in range(min_words):
                if pred_words[j] == target_words[j]:
                    self.correct_words += 1
            
            # Sequence-level accuracy
            self.total_sequences += 1
            if pred_text == target_text:
                self.correct_sequences += 1
            
            # Paragraph-level metrics
            pred_paragraphs = self._text_to_paragraphs(pred_text)
            target_paragraphs = self._text_to_paragraphs(target_text)
            
            self.total_paragraphs += len(target_paragraphs)
            
            # Count matching paragraphs (ordered)
            min_paras = min(len(pred_paragraphs), len(target_paragraphs))
            for j in range(min_paras):
                if pred_paragraphs[j] == target_paragraphs[j]:
                    self.correct_paragraphs += 1
            
            # Compute edit distance operations
            ops = self._compute_edit_distance_ops(pred_seq, target_seq)
            self.insertions += ops['insertions']
            self.deletions += ops['deletions']
            self.substitutions += ops['substitutions']
            
            # Special token errors
            self._update_special_token_errors(pred_seq, target_seq)
    
    def _update_special_token_errors(self, pred_seq: List[int], 
                                   target_seq: List[int]):
        """Track errors in special tokens (line breaks, paragraph breaks)"""
        
        # Convert sequences to token types
        pred_tokens = []
        target_tokens = []
        
        for idx in pred_seq:
            if idx in self.idx_to_char:
                char = self.idx_to_char[idx]
                if char == self.line_token:
                    pred_tokens.append('NL')
                elif char == self.paragraph_token:
                    pred_tokens.append('NP')
                elif char not in self.ignore_tokens:
                    pred_tokens.append('CHAR')
        
        for idx in target_seq:
            if idx in self.idx_to_char:
                char = self.idx_to_char[idx]
                if char == self.line_token:
                    target_tokens.append('NL')
                    self.total_line_breaks += 1
                elif char == self.paragraph_token:
                    target_tokens.append('NP')
                    self.total_paragraph_breaks += 1
                elif char not in self.ignore_tokens:
                    target_tokens.append('CHAR')
        
        # Count mismatches in special tokens
        min_len = min(len(pred_tokens), len(target_tokens))
        for i in range(min_len):
            if target_tokens[i] in ['NL', 'NP'] and pred_tokens[i] != target_tokens[i]:
                if target_tokens[i] == 'NL':
                    self.line_break_errors += 1
                else:
                    self.paragraph_break_errors += 1
    
    def compute_all_metrics(self) -> Dict[str, float]:
        """Compute all metrics"""
        
        metrics = {}
        
        # Character-level metrics
        if self.total_chars > 0:
            metrics['character_accuracy'] = self.correct_chars / self.total_chars
            metrics['character_error_rate'] = 1 - metrics['character_accuracy']
            
            # CER components
            total_errors = self.insertions + self.deletions + self.substitutions
            metrics['insertion_rate'] = self.insertions / self.total_chars
            metrics['deletion_rate'] = self.deletions / self.total_chars
            metrics['substitution_rate'] = self.substitutions / self.total_chars
        
        # Word-level metrics
        if self.total_words > 0:
            metrics['word_accuracy'] = self.correct_words / self.total_words
            metrics['word_error_rate'] = 1 - metrics['word_accuracy']
        
        # Sequence-level metrics
        if self.total_sequences > 0:
            metrics['sequence_accuracy'] = self.correct_sequences / self.total_sequences
        
        # Paragraph-level metrics
        if self.total_paragraphs > 0:
            metrics['paragraph_accuracy'] = self.correct_paragraphs / self.total_paragraphs
        
        # Special token metrics
        if self.total_line_breaks > 0:
            metrics['line_break_accuracy'] = 1 - (self.line_break_errors / self.total_line_breaks)
        
        if self.total_paragraph_breaks > 0:
            metrics['paragraph_break_accuracy'] = 1 - (self.paragraph_break_errors / self.total_paragraph_breaks)
        
        # Per-character error rates
        char_error_rates = {}
        for char, count in self.char_counts.items():
            if count > 0:
                errors = self.char_errors.get(char, 0)
                char_error_rates[char] = errors / count
        
        if char_error_rates:
            metrics['mean_char_error_rate'] = np.mean(list(char_error_rates.values()))
            metrics['worst_char_error_rate'] = max(char_error_rates.values())
            
            # Find character with highest error rate
            worst_char = max(char_error_rates.items(), key=lambda x: x[1])
            metrics['worst_character'] = worst_char[0]
            metrics['worst_character_error_rate'] = worst_char[1]
        
        # Confusion statistics
        if self.confusions:
            metrics['total_confusions'] = sum(self.confusions.values())
            metrics['most_common_confusion'] = self.confusions.most_common(1)[0][0]
            metrics['most_common_confusion_count'] = self.confusions.most_common(1)[0][1]
        
        # Summary statistics
        metrics['total_characters'] = self.total_chars
        metrics['total_words'] = self.total_words
        metrics['total_sequences'] = self.total_sequences
        metrics['total_paragraphs'] = self.total_paragraphs
        metrics['total_errors'] = self.insertions + self.deletions + self.substitutions
        
        return metrics
    
    def get_detailed_char_stats(self, top_n: int = 20) -> Dict:
        """Get detailed character-level statistics"""
        
        stats = {}
        
        # Characters with highest error counts
        error_chars = sorted(
            self.char_errors.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:top_n]
        
        stats['high_error_characters'] = [
            {
                'character': char,
                'error_count': errors,
                'total_occurrences': self.char_counts.get(char, 0),
                'error_rate': errors / self.char_counts.get(char, 1)
            }
            for char, errors in error_chars
        ]
        
        # Most common confusions
        common_confusions = self.confusions.most_common(top_n)
        stats['common_confusions'] = [
            {
                'confusion': conf,
                'count': count
            }
            for conf, count in common_confusions
        ]
        
        # Character coverage
        stats['total_unique_characters'] = len(self.char_counts)
        stats['characters_with_errors'] = len(self.char_errors)
        
        # Character distribution
        total_chars = sum(self.char_counts.values())
        if total_chars > 0:
            char_frequencies = [
                (char, count, count / total_chars)
                for char, count in self.char_counts.most_common(top_n)
            ]
            stats['character_frequencies'] = char_frequencies
        
        return stats
    
    def print_summary(self):
        """Print comprehensive metrics summary"""
        
        metrics = self.compute_all_metrics()
        char_stats = self.get_detailed_char_stats(10)
        
        print("=" * 80)
        print("NEPALI HANDWRITTEN OCR METRICS SUMMARY")
        print("=" * 80)
        
        print("\nOVERALL METRICS:")
        print("-" * 40)
        print(f"Character Accuracy:      {metrics.get('character_accuracy', 0):.4f}")
        print(f"Character Error Rate:    {metrics.get('character_error_rate', 0):.4f}")
        print(f"Word Accuracy:           {metrics.get('word_accuracy', 0):.4f}")
        print(f"Word Error Rate:         {metrics.get('word_error_rate', 0):.4f}")
        print(f"Sequence Accuracy:       {metrics.get('sequence_accuracy', 0):.4f}")
        print(f"Paragraph Accuracy:      {metrics.get('paragraph_accuracy', 0):.4f}")
        
        print("\nERROR BREAKDOWN:")
        print("-" * 40)
        print(f"Insertions:              {self.insertions:,} ({metrics.get('insertion_rate', 0):.4f})")
        print(f"Deletions:               {self.deletions:,} ({metrics.get('deletion_rate', 0):.4f})")
        print(f"Substitutions:           {self.substitutions:,} ({metrics.get('substitution_rate', 0):.4f})")
        print(f"Total Errors:            {metrics.get('total_errors', 0):,}")
        
        print("\nSPECIAL TOKEN ACCURACY:")
        print("-" * 40)
        print(f"Line Break Accuracy:     {metrics.get('line_break_accuracy', 0):.4f}")
        print(f"Paragraph Break Accuracy:{metrics.get('paragraph_break_accuracy', 0):.4f}")
        
        if char_stats['high_error_characters']:
            print("\nTOP ERROR-PRONE CHARACTERS:")
            print("-" * 40)
            print(f"{'Character':<10} {'Errors':<10} {'Total':<10} {'Error Rate':<10}")
            print("-" * 40)
            for char_stat in char_stats['high_error_characters']:
                print(f"{char_stat['character']:<10} "
                      f"{char_stat['error_count']:<10} "
                      f"{char_stat['total_occurrences']:<10} "
                      f"{char_stat['error_rate']:<10.4f}")
        
        if char_stats['common_confusions']:
            print("\nTOP CONFUSIONS:")
            print("-" * 40)
            for i, conf_stat in enumerate(char_stats['common_confusions'][:5], 1):
                print(f"{i}. {conf_stat['confusion']}: {conf_stat['count']}")
        
        print("\nSTATISTICS:")
        print("-" * 40)
        print(f"Total Characters:        {metrics.get('total_characters', 0):,}")
        print(f"Total Words:            {metrics.get('total_words', 0):,}")
        print(f"Total Sequences:        {metrics.get('total_sequences', 0):,}")
        print(f"Total Paragraphs:       {metrics.get('total_paragraphs', 0):,}")
        print(f"Unique Characters:      {char_stats['total_unique_characters']:,}")
        print(f"Characters with Errors: {char_stats['characters_with_errors']:,}")
        
        print("=" * 80)

def compute_wer(predictions: List[str], targets: List[str]) -> float:
    """Compute Word Error Rate"""
    total_errors = 0
    total_words = 0
    
    for pred, target in zip(predictions, targets):
        pred_words = pred.split()
        target_words = target.split()
        
        # Compute edit distance between word sequences
        distance = editdistance.eval(pred_words, target_words)
        
        total_errors += distance
        total_words += len(target_words)
    
    return total_errors / total_words if total_words > 0 else 0

def compute_cer(predictions: List[str], targets: List[str]) -> float:
    """Compute Character Error Rate"""
    total_errors = 0
    total_chars = 0
    
    for pred, target in zip(predictions, targets):
        # Remove only extra whitespace, keep structure
        pred_chars = list(pred)
        target_chars = list(target)
        
        distance = editdistance.eval(pred_chars, target_chars)
        
        total_errors += distance
        total_chars += len(target_chars)
    
    return total_errors / total_chars if total_chars > 0 else 0.0


def compute_wer(predictions: List[str], targets: List[str]) -> float:
    """Compute Word Error Rate"""
    total_errors = 0
    total_words = 0
    
    for pred, target in zip(predictions, targets):
        pred_words = pred.split()
        target_words = target.split()
        
        distance = editdistance.eval(pred_words, target_words)
        
        total_errors += distance
        total_words += len(target_words)
    
    return total_errors / total_words if total_words > 0 else 0.0

def compute_sequence_accuracy(predictions: List[str], targets: List[str]) -> float:
    """Compute exact sequence match accuracy"""
    correct = 0
    total = len(predictions)
    
    for pred, target in zip(predictions, targets):
        if pred == target:
            correct += 1
    
    return correct / total if total > 0 else 0

def compute_special_token_accuracy(predictions: List[List[int]], 
                                 targets: List[List[int]],
                                 token_id: int,
                                 idx_to_char: Dict[int, str]) -> float:
    """Compute accuracy for specific special tokens"""
    
    token_char = idx_to_char.get(token_id, '')
    if not token_char:
        return 0.0
    
    total_tokens = 0
    correct_tokens = 0
    
    for pred_seq, target_seq in zip(predictions, targets):
        # Count occurrences in target
        target_count = sum(1 for idx in target_seq if idx == token_id)
        total_tokens += target_count
        
        # Count matches
        # Align sequences for comparison
        pred_positions = [i for i, idx in enumerate(pred_seq) if idx == token_id]
        target_positions = [i for i, idx in enumerate(target_seq) if idx == token_id]
        
        # Count matching positions
        common_positions = set(pred_positions) & set(target_positions)
        correct_tokens += len(common_positions)
    
    return correct_tokens / total_tokens if total_tokens > 0 else 0