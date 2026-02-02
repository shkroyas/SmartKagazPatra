import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple
import numpy as np

class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing"""
    
    def __init__(self, 
                 smoothing: float = 0.1, 
                 ignore_index: int = -100,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.reduction = reduction
        
        self.confidence = 1.0 - smoothing
        self.log_softmax = nn.LogSoftmax(dim=-1)
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: (batch_size, seq_len, vocab_size)
            targets: (batch_size, seq_len)
        Returns:
            loss: scalar
        """
        vocab_size = logits.size(-1)
        
        # Create smoothed targets
        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (vocab_size - 1))
            
            # Scatter the confidence to true labels
            targets = targets.unsqueeze(-1)
            true_dist.scatter_(-1, targets, self.confidence)
            
            # Handle ignore index
            if self.ignore_index >= 0:
                ignore_mask = targets.squeeze(-1) == self.ignore_index
                true_dist[ignore_mask] = 0
        
        # Compute loss
        log_probs = self.log_softmax(logits)
        loss = -torch.sum(true_dist * log_probs, dim=-1)
        
        # Apply ignore mask
        if self.ignore_index >= 0:
            ignore_mask = targets.squeeze(-1) == self.ignore_index
            loss[ignore_mask] = 0
        
        # Apply reduction
        if self.reduction == 'mean':
            non_zero = (loss != 0).sum()
            if non_zero > 0:
                loss = loss.sum() / non_zero
            else:
                loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        
        return loss

class FocalLoss(nn.Module):
    """Focal loss for handling class imbalance"""
    
    def __init__(self,
                 gamma: float = 2.0,
                 alpha: Optional[List[float]] = None,
                 ignore_index: int = -100,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.gamma = gamma
        self.alpha = alpha
        self.ignore_index = ignore_index
        self.reduction = reduction
        
        if alpha is not None:
            self.alpha = torch.tensor(alpha)
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        
        log_probs = F.log_softmax(logits, dim=-1)
        ce_loss = F.nll_loss(log_probs, targets, 
                           reduction='none', 
                           ignore_index=self.ignore_index)
        
        # Get probabilities
        probs = torch.exp(log_probs)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Compute focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != targets.device:
                self.alpha = self.alpha.to(targets.device)
            alpha = self.alpha.gather(0, targets)
            focal_weight = alpha * focal_weight
        
        # Apply ignore mask
        if self.ignore_index >= 0:
            ignore_mask = targets == self.ignore_index
            focal_weight[ignore_mask] = 0
            ce_loss[ignore_mask] = 0
        
        # Compute loss
        loss = focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == 'mean':
            non_zero = (loss != 0).sum()
            if non_zero > 0:
                loss = loss.sum() / non_zero
            else:
                loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        
        return loss

class CTCLoss_Alternative(nn.Module):
    """CTC-like loss without actual CTC (for comparison)"""
    
    def __init__(self,
                 blank_index: int = 0,
                 reduction: str = 'mean'):
        super().__init__()
        
        self.blank_index = blank_index
        self.reduction = reduction
        self.ce_loss = nn.CrossEntropyLoss(ignore_index=blank_index)
    
    def forward(self,
                logits: torch.Tensor,
                targets: torch.Tensor,
                target_lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Simplified alignment loss
        """
        # Simple cross-entropy with blank token handling
        return self.ce_loss(logits.view(-1, logits.size(-1)), 
                          targets.view(-1))

class MultiTaskLoss(nn.Module):
    """Multi-task loss combining multiple objectives"""
    
    def __init__(self,
                 losses: List[nn.Module],
                 weights: Optional[List[float]] = None):
        super().__init__()
        
        self.losses = nn.ModuleList(losses)
        
        if weights is None:
            weights = [1.0] * len(losses)
        self.weights = weights
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor,
                *args, **kwargs) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        
        total_loss = 0
        loss_dict = {}
        
        for i, loss_fn in enumerate(self.losses):
            loss = loss_fn(logits, targets, *args, **kwargs)
            weighted_loss = self.weights[i] * loss
            
            total_loss += weighted_loss
            loss_dict[f'loss_{i}'] = loss
            loss_dict[f'weighted_loss_{i}'] = weighted_loss
        
        loss_dict['total_loss'] = total_loss
        
        return total_loss, loss_dict

class AdaptiveLossWeighting(nn.Module):
    """Automatically adjust loss weights based on task difficulty"""
    
    def __init__(self,
                 num_tasks: int,
                 init_weights: Optional[List[float]] = None,
                 update_freq: int = 100):
        super().__init__()
        
        self.num_tasks = num_tasks
        
        if init_weights is None:
            init_weights = [1.0] * num_tasks
        
        # Learnable loss weights
        self.log_weights = nn.Parameter(
            torch.log(torch.tensor(init_weights, dtype=torch.float32))
        )
        
        self.update_freq = update_freq
        self.step_count = 0
        
        # Track loss statistics
        self.register_buffer('loss_history', 
                           torch.zeros(num_tasks, update_freq))
        self.register_buffer('history_idx', torch.zeros(1, dtype=torch.long))
    
    def forward(self, losses: List[torch.Tensor]) -> torch.Tensor:
        """Compute weighted loss with adaptive weights"""
        
        weights = torch.exp(self.log_weights)
        
        # Update loss history
        idx = self.history_idx.item()
        for i, loss in enumerate(losses):
            self.loss_history[i, idx] = loss.detach()
        
        self.history_idx[0] = (idx + 1) % self.update_freq
        self.step_count += 1
        
        # Update weights periodically
        if self.step_count % self.update_freq == 0:
            self._update_weights()
        
        # Compute weighted loss
        total_loss = 0
        for i, loss in enumerate(losses):
            total_loss += weights[i] * loss
        
        return total_loss
    
    def _update_weights(self):
        """Update weights based on loss statistics"""
        with torch.no_grad():
            # Compute mean loss for each task
            mean_losses = self.loss_history.mean(dim=1)
            
            # Normalize losses
            norm_losses = mean_losses / mean_losses.mean()
            
            # Update weights inversely proportional to normalized loss
            # Tasks with higher loss get higher weight
            new_weights = 1.0 / (norm_losses + 1e-8)
            new_weights = new_weights / new_weights.sum() * self.num_tasks
            
            # Update with momentum
            current_weights = torch.exp(self.log_weights)
            updated_weights = 0.9 * current_weights + 0.1 * new_weights
            
            self.log_weights.data = torch.log(updated_weights)

class CurriculumLoss(nn.Module):
    """Curriculum learning loss that adapts difficulty"""
    
    def __init__(self,
                 base_loss: nn.Module,
                 initial_seq_len: int = 50,
                 max_seq_len: int = 1024,
                 increase_freq: int = 1000):
        super().__init__()
        
        self.base_loss = base_loss
        self.current_seq_len = initial_seq_len
        self.max_seq_len = max_seq_len
        self.increase_freq = increase_freq
        self.step_count = 0
    
    def forward(self, 
                logits: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        
        # Truncate sequences to current curriculum length
        if self.current_seq_len < logits.size(1):
            logits = logits[:, :self.current_seq_len, :]
            targets = targets[:, :self.current_seq_len]
        
        # Compute loss
        loss = self.base_loss(logits, targets)
        
        # Update curriculum
        self.step_count += 1
        if self.step_count % self.increase_freq == 0:
            self.current_seq_len = min(
                self.current_seq_len * 2, 
                self.max_seq_len
            )
            print(f"Curriculum: Increased sequence length to {self.current_seq_len}")
        
        return loss

class NepaliAwareLoss(nn.Module):
    """Loss function with Nepali script-specific considerations"""
    
    def __init__(self,
                 char_groups: Dict[str, List[str]],
                 group_weights: Optional[Dict[str, float]] = None,
                 base_smoothing: float = 0.1,
                 ignore_index: int = -100):
        super().__init__()
        
        self.char_groups = char_groups
        self.base_loss = LabelSmoothingCrossEntropy(
            smoothing=base_smoothing,
            ignore_index=ignore_index
        )
        
        # Create group mappings
        self.group_mapping = {}
        self.group_weights = {}
        
        for group_name, chars in char_groups.items():
            for char in chars:
                self.group_mapping[char] = group_name
            
            if group_weights and group_name in group_weights:
                self.group_weights[group_name] = group_weights[group_name]
            else:
                self.group_weights[group_name] = 1.0
    
    def forward(self,
                logits: torch.Tensor,
                targets: torch.Tensor,
                idx_to_char: Dict[int, str]) -> torch.Tensor:
        
        # Get base loss
        base_loss = self.base_loss(logits, targets)
        
        # Compute group-specific losses
        group_losses = {}
        batch_size, seq_len = targets.shape
        
        for group_name in self.char_groups.keys():
            # Create mask for characters in this group
            group_mask = torch.zeros_like(targets, dtype=torch.bool)
            
            for pos in range(batch_size):
                for t in range(seq_len):
                    char_idx = targets[pos, t].item()
                    if char_idx in idx_to_char:
                        char = idx_to_char[char_idx]
                        if char in self.group_mapping:
                            if self.group_mapping[char] == group_name:
                                group_mask[pos, t] = True
            
            if group_mask.any():
                # Extract logits and targets for this group
                group_logits = logits[group_mask.unsqueeze(-1).expand_as(logits)].view(-1, logits.size(-1))
                group_targets = targets[group_mask].view(-1)
                
                group_loss = self.base_loss(group_logits, group_targets)
                group_losses[group_name] = group_loss
        
        # Compute weighted loss
        total_loss = base_loss
        for group_name, loss in group_losses.items():
            weight = self.group_weights.get(group_name, 1.0)
            total_loss += weight * loss
        
        # Normalize
        total_loss = total_loss / (1 + len(group_losses))
        
        return total_loss

def get_loss_function(loss_name: str, **kwargs) -> nn.Module:
    """Factory function to get loss by name"""
    
    loss_registry = {
        'cross_entropy': nn.CrossEntropyLoss,
        'label_smoothing': LabelSmoothingCrossEntropy,
        'focal': FocalLoss,
        'multi_task': MultiTaskLoss,
        'curriculum': CurriculumLoss,
    }
    
    if loss_name not in loss_registry:
        raise ValueError(f"Unknown loss: {loss_name}. "
                        f"Available: {list(loss_registry.keys())}")
    
    return loss_registry[loss_name](**kwargs)

def create_nepali_char_groups() -> Dict[str, List[str]]:
    """Create character groups for Nepali script"""
    
    # Define Nepali character groups
    char_groups = {
        'vowels': [
            'अ', 'आ', 'इ', 'ई', 'उ', 'ऊ', 'ऋ', 'ए', 'ऐ', 'ओ', 'औ'
        ],
        'consonants': [
            'क', 'ख', 'ग', 'घ', 'ङ', 'च', 'छ', 'ज', 'झ', 'ञ',
            'ट', 'ठ', 'ड', 'ढ', 'ण', 'त', 'थ', 'द', 'ध', 'न',
            'प', 'फ', 'ब', 'भ', 'म', 'य', 'र', 'ल', 'व', 'श',
            'ष', 'स', 'ह', 'क्ष', 'त्र', 'ज्ञ'
        ],
        'matras': [
            'ा', 'ि', 'ी', 'ु', 'ू', 'ृ', 'े', 'ै', 'ो', 'ौ',
            'ं', 'ः', 'ँ', '़'
        ],
        'digits': [str(i) for i in range(10)],
        'punctuation': [
            '।', '॥', ',', '.', ';', ':', '?', '!', '"', "'",
            '(', ')', '[', ']', '{', '}'
        ],
        'special': ['<NL>', '<NP>']
    }
    
    return char_groups