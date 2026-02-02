import numpy as np
import torch
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix as sk_confusion_matrix
from typing import List, Dict, Tuple, Optional
from pathlib import Path

class NepaliConfusionMatrix:
    """Unicode-safe confusion matrix for Nepali Devanagari characters"""
    
    def __init__(self, 
                 idx_to_char: Dict[int, str],
                 char_to_idx: Dict[str, int],
                 normalize: bool = True,
                 include_special_tokens: bool = False):
        
        self.idx_to_char = {int(k): v for k, v in idx_to_char.items()}
        self.char_to_idx = char_to_idx
        self.normalize = normalize
        self.include_special_tokens = include_special_tokens
        
        # Filter special tokens if needed
        self.special_tokens = ['<SOS>', '<EOS>', '<PAD>', '<NL>', '<NP>']
        
        if not include_special_tokens:
            self.valid_indices = [
                idx for idx, char in self.idx_to_char.items() 
                if char not in self.special_tokens
            ]
        else:
            self.valid_indices = list(self.idx_to_char.keys())
        
        self.valid_indices.sort()
        
        # Create mapping from filtered index to original index
        self.filtered_to_original = {
            i: orig_idx for i, orig_idx in enumerate(self.valid_indices)
        }
        self.original_to_filtered = {
            orig_idx: i for i, orig_idx in enumerate(self.valid_indices)
        }
        
        # Initialize confusion matrix
        n_classes = len(self.valid_indices)
        self.confusion_matrix = np.zeros((n_classes, n_classes), dtype=np.float32)
        self.total_predictions = 0
        
    def update(self, predictions: torch.Tensor, targets: torch.Tensor):
        """Update confusion matrix with new predictions"""
        predictions_np = predictions.cpu().numpy().flatten()
        targets_np = targets.cpu().numpy().flatten()
        
        # Filter out special tokens if needed
        if not self.include_special_tokens:
            mask = np.isin(targets_np, self.valid_indices) & np.isin(predictions_np, self.valid_indices)
            predictions_np = predictions_np[mask]
            targets_np = targets_np[mask]
        
        # Map indices to filtered space
        predictions_filtered = np.vectorize(
            lambda x: self.original_to_filtered.get(x, -1)
        )(predictions_np)
        targets_filtered = np.vectorize(
            lambda x: self.original_to_filtered.get(x, -1)
        )(targets_np)
        
        # Remove invalid mappings
        valid_mask = (predictions_filtered >= 0) & (targets_filtered >= 0)
        predictions_filtered = predictions_filtered[valid_mask]
        targets_filtered = targets_filtered[valid_mask]
        
        # Update confusion matrix
        cm_update = sk_confusion_matrix(
            targets_filtered,
            predictions_filtered,
            labels=list(range(len(self.valid_indices)))
        )
        
        self.confusion_matrix += cm_update
        self.total_predictions += len(predictions_filtered)
    
    def compute_metrics(self) -> Dict[str, float]:
        """Compute various metrics from confusion matrix"""
        metrics = {}
        
        # Normalize confusion matrix if requested
        cm = self.confusion_matrix.copy()
        if self.normalize:
            row_sums = cm.sum(axis=1)
            row_sums[row_sums == 0] = 1  # Avoid division by zero
            cm = cm / row_sums[:, np.newaxis]
        
        # Overall accuracy
        correct = np.trace(cm)
        total = cm.sum()
        metrics['overall_accuracy'] = correct / total if total > 0 else 0
        
        # Per-class accuracy (diagonal)
        per_class_acc = np.diag(cm) / (cm.sum(axis=1) + 1e-10)
        metrics['mean_class_accuracy'] = per_class_acc.mean()
        
        # Per-class precision, recall, f1
        true_positives = np.diag(cm)
        false_positives = cm.sum(axis=0) - true_positives
        false_negatives = cm.sum(axis=1) - true_positives
        
        precision = true_positives / (true_positives + false_positives + 1e-10)
        recall = true_positives / (true_positives + false_negatives + 1e-10)
        f1 = 2 * precision * recall / (precision + recall + 1e-10)
        
        metrics['mean_precision'] = precision.mean()
        metrics['mean_recall'] = recall.mean()
        metrics['mean_f1'] = f1.mean()
        
        # Character-level CER approximation
        substitution_errors = cm.sum() - np.trace(cm)
        metrics['substitution_error_rate'] = substitution_errors / total if total > 0 else 0
        
        return metrics
    
    def get_top_errors(self, n: int = 10) -> List[Tuple[str, str, float]]:
        """Get top n most common errors"""
        cm = self.confusion_matrix.copy()
        
        # Zero out diagonal (correct predictions)
        np.fill_diagonal(cm, 0)
        
        # Find top error positions
        flat_indices = np.argsort(cm.flatten())[::-1][:n]
        rows, cols = np.unravel_index(flat_indices, cm.shape)
        
        top_errors = []
        for row, col in zip(rows, cols):
            if cm[row, col] > 0:
                true_char_idx = self.filtered_to_original[row]
                pred_char_idx = self.filtered_to_original[col]
                true_char = self.idx_to_char[true_char_idx]
                pred_char = self.idx_to_char[pred_char_idx]
                count = cm[row, col]
                percentage = (count / cm.sum()) * 100
                
                top_errors.append((true_char, pred_char, count, percentage))
        
        return top_errors
    
    def plot(self, 
             save_path: Optional[str] = None,
             figsize: Tuple[int, int] = (20, 18),
             fontsize: int = 10,
             dpi: int = 300):
        """Plot confusion matrix"""
        cm = self.confusion_matrix.copy()
        
        if self.normalize:
            row_sums = cm.sum(axis=1)
            row_sums[row_sums == 0] = 1
            cm = cm / row_sums[:, np.newaxis]
            fmt = '.2f'
            vmax = 1.0
        else:
            fmt = 'd'
            vmax = cm.max()
        
        # Get character labels
        labels = [self.idx_to_char[self.filtered_to_original[i]] 
                 for i in range(len(self.valid_indices))]
        
        # Handle Unicode characters for plotting
        labels_display = []
        for label in labels:
            if len(label) > 1 and label.startswith('\\u'):
                # Convert Unicode escape sequence
                try:
                    label = label.encode().decode('unicode_escape')
                except:
                    pass
            labels_display.append(label)
        
        plt.figure(figsize=figsize, dpi=dpi)
        
        # Create mask for zero values (to make plot cleaner)
        mask = cm == 0
        
        # Plot heatmap
        sns.heatmap(cm, 
                   annot=True, 
                   fmt=fmt,
                   cmap='Blues',
                   square=True,
                   cbar_kws={'shrink': 0.8},
                   xticklabels=labels_display,
                   yticklabels=labels_display,
                   vmin=0,
                   vmax=vmax,
                   mask=mask if self.normalize else None)
        
        plt.title('Nepali Handwritten Character Confusion Matrix', fontsize=16, pad=20)
        plt.xlabel('Predicted Character', fontsize=14)
        plt.ylabel('True Character', fontsize=14)
        plt.xticks(rotation=90, fontsize=fontsize)
        plt.yticks(rotation=0, fontsize=fontsize)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=dpi)
            plt.close()
        else:
            plt.show()
    
    def save(self, path: str):
        """Save confusion matrix data"""
        data = {
            'confusion_matrix': self.confusion_matrix.tolist(),
            'idx_to_char': self.idx_to_char,
            'char_to_idx': self.char_to_idx,
            'valid_indices': self.valid_indices,
            'filtered_to_original': self.filtered_to_original,
            'original_to_filtered': self.original_to_filtered,
            'total_predictions': self.total_predictions,
            'normalize': self.normalize,
            'include_special_tokens': self.include_special_tokens
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path: str):
        """Load confusion matrix from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Reconstruct object
        obj = cls(
            idx_to_char=data['idx_to_char'],
            char_to_idx=data['char_to_idx'],
            normalize=data['normalize'],
            include_special_tokens=data['include_special_tokens']
        )
        
        obj.confusion_matrix = np.array(data['confusion_matrix'])
        obj.valid_indices = data['valid_indices']
        obj.filtered_to_original = {int(k): v for k, v in data['filtered_to_original'].items()}
        obj.original_to_filtered = {int(k): v for k, v in data['original_to_filtered'].items()}
        obj.total_predictions = data['total_predictions']
        
        return obj
    
    def export_to_csv(self, path: str):
        """Export confusion matrix data to CSV"""
        labels = [self.idx_to_char[self.filtered_to_original[i]] 
                 for i in range(len(self.valid_indices))]
        
        # Create DataFrame
        df = pd.DataFrame(self.confusion_matrix, 
                         index=labels, 
                         columns=labels)
        
        # Add summary statistics
        df['True_Total'] = df.sum(axis=1)
        df['Correct'] = np.diag(self.confusion_matrix)
        df['Accuracy'] = df['Correct'] / df['True_Total']
        
        # Add a total row
        df.loc['Pred_Total'] = df.sum(axis=0)
        
        df.to_csv(path, encoding='utf-8-sig')
    
    def print_summary(self):
        """Print summary of confusion matrix analysis"""
        metrics = self.compute_metrics()
        top_errors = self.get_top_errors(10)
        
        print("=" * 80)
        print("CONFUSION MATRIX SUMMARY")
        print("=" * 80)
        print(f"Total predictions: {self.total_predictions:,}")
        print(f"Number of classes: {len(self.valid_indices)}")
        print()
        print("Overall Metrics:")
        print(f"  Overall Accuracy: {metrics['overall_accuracy']:.4f}")
        print(f"  Mean Class Accuracy: {metrics['mean_class_accuracy']:.4f}")
        print(f"  Mean Precision: {metrics['mean_precision']:.4f}")
        print(f"  Mean Recall: {metrics['mean_recall']:.4f}")
        print(f"  Mean F1-Score: {metrics['mean_f1']:.4f}")
        print(f"  Substitution Error Rate: {metrics['substitution_error_rate']:.4f}")
        print()
        
        if top_errors:
            print("Top 10 Most Common Errors:")
            print("-" * 80)
            print(f"{'True Char':<15} {'Pred Char':<15} {'Count':<10} {'Percentage':<10}")
            print("-" * 80)
            for true_char, pred_char, count, percentage in top_errors:
                print(f"{true_char:<15} {pred_char:<15} {count:<10} {percentage:<10.2f}%")
        
        print("=" * 80)

def create_character_error_analysis(predictions: List[str], 
                                    targets: List[str],
                                    idx_to_char: Dict[int, str]) -> Dict:
    """Create detailed character error analysis"""
    
    # Initialize error tracking
    error_analysis = {
        'character_errors': {},
        'confusions': {},
        'per_character_stats': {},
        'insertion_errors': 0,
        'deletion_errors': 0,
        'substitution_errors': 0,
        'total_characters': 0
    }
    
    for pred_seq, target_seq in zip(predictions, targets):
        # Convert token indices to characters
        pred_chars = []
        target_chars = []
        
        for idx in pred_seq:
            if idx in idx_to_char:
                char = idx_to_char[idx]
                if char not in ['<SOS>', '<EOS>', '<PAD>']:
                    pred_chars.append(char)
        
        for idx in target_seq:
            if idx in idx_to_char:
                char = idx_to_char[idx]
                if char not in ['<SOS>', '<EOS>', '<PAD>']:
                    target_chars.append(char)
        
        # Character-level alignment for error analysis
        # Using simple dynamic programming for alignment
        n = len(target_chars)
        m = len(pred_chars)
        
        # Initialize DP table for edit distance
        dp = [[0] * (m + 1) for _ in range(n + 1)]
        
        for i in range(n + 1):
            dp[i][0] = i  # Deletions
        
        for j in range(m + 1):
            dp[0][j] = j  # Insertions
        
        # Fill DP table
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                if target_chars[i-1] == pred_chars[j-1]:
                    dp[i][j] = dp[i-1][j-1]
                else:
                    dp[i][j] = min(
                        dp[i-1][j] + 1,    # Deletion
                        dp[i][j-1] + 1,    # Insertion
                        dp[i-1][j-1] + 1   # Substitution
                    )
        
        # Trace back to find errors
        i, j = n, m
        while i > 0 or j > 0:
            if i > 0 and j > 0 and target_chars[i-1] == pred_chars[j-1]:
                # Match
                i -= 1
                j -= 1
            else:
                # Error
                if i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
                    # Substitution
                    error_analysis['substitution_errors'] += 1
                    true_char = target_chars[i-1]
                    pred_char = pred_chars[j-1]
                    
                    # Update confusion matrix
                    key = f"{true_char}->{pred_char}"
                    error_analysis['confusions'][key] = error_analysis['confusions'].get(key, 0) + 1
                    
                    # Update character error stats
                    if true_char not in error_analysis['character_errors']:
                        error_analysis['character_errors'][true_char] = 0
                    error_analysis['character_errors'][true_char] += 1
                    
                    i -= 1
                    j -= 1
                    
                elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
                    # Deletion
                    error_analysis['deletion_errors'] += 1
                    true_char = target_chars[i-1]
                    
                    # Update character error stats
                    if true_char not in error_analysis['character_errors']:
                        error_analysis['character_errors'][true_char] = 0
                    error_analysis['character_errors'][true_char] += 1
                    
                    i -= 1
                    
                else:
                    # Insertion
                    error_analysis['insertion_errors'] += 1
                    pred_char = pred_chars[j-1]
                    
                    # Update insertion stats
                    if pred_char not in error_analysis['character_errors']:
                        error_analysis['character_errors'][pred_char] = 0
                    error_analysis['character_errors'][pred_char] += 1
                    
                    j -= 1
        
        error_analysis['total_characters'] += n
    
    # Calculate error rates
    total_errors = (error_analysis['insertion_errors'] + 
                   error_analysis['deletion_errors'] + 
                   error_analysis['substitution_errors'])
    
    error_analysis['character_error_rate'] = (
        total_errors / error_analysis['total_characters']
        if error_analysis['total_characters'] > 0 else 0
    )
    
    # Sort confusions by frequency
    error_analysis['confusions'] = dict(
        sorted(error_analysis['confusions'].items(), 
               key=lambda x: x[1], reverse=True)
    )
    
    # Sort character errors by frequency
    error_analysis['character_errors'] = dict(
        sorted(error_analysis['character_errors'].items(),
               key=lambda x: x[1], reverse=True)
    )
    
    return error_analysis