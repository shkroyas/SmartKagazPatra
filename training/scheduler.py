import torch
import numpy as np
import math
import time
from typing import List, Optional, Callable
from torch.optim.lr_scheduler import _LRScheduler

class CosineWithWarmup(_LRScheduler):
    """Cosine annealing with warmup"""
    
    def __init__(self, 
                 optimizer: torch.optim.Optimizer,
                 warmup_epochs: int,
                 total_epochs: int,
                 min_lr: float = 1e-6,
                 last_epoch: int = -1):
        
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.max_lr = optimizer.param_groups[0]['lr']
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            progress = self.last_epoch / self.warmup_epochs
            lr = self.min_lr + (self.max_lr - self.min_lr) * progress
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / \
                      (self.total_epochs - self.warmup_epochs)
            progress = min(progress, 1.0)
            
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            lr = self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
        
        return [lr for _ in self.base_lrs]

class LinearWarmupCosineAnnealing(_LRScheduler):
    """Linear warmup followed by cosine annealing"""
    
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 warmup_steps: int,
                 total_steps: int,
                 min_lr: float = 1e-6,
                 last_epoch: int = -1):
        
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        self.max_lr = optimizer.param_groups[0]['lr']
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.warmup_steps:
            # Linear warmup
            progress = self.last_epoch / self.warmup_steps
            lr = self.min_lr + (self.max_lr - self.min_lr) * progress
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_steps) / \
                      (self.total_steps - self.warmup_steps)
            progress = min(progress, 1.0)
            
            cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
            lr = self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
        
        return [lr for _ in self.base_lrs]

class OneCycleLR(_LRScheduler):
    """One cycle learning rate policy"""
    
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 max_lr: float,
                 total_steps: int,
                 pct_start: float = 0.3,
                 anneal_strategy: str = 'cos',
                 div_factor: float = 25.0,
                 final_div_factor: float = 1e4,
                 last_epoch: int = -1):
        
        self.max_lr = max_lr
        self.total_steps = total_steps
        self.pct_start = pct_start
        self.anneal_strategy = anneal_strategy
        self.div_factor = div_factor
        self.final_div_factor = final_div_factor
        
        # Initial learning rate
        self.initial_lr = max_lr / div_factor
        # Final learning rate
        self.final_lr = self.initial_lr / final_div_factor
        
        # Steps for each phase
        self.anneal_steps = int(total_steps * pct_start)
        self.cool_down_steps = total_steps - self.anneal_steps
        
        super().__init__(optimizer, last_epoch)
    
    def get_lr(self):
        if self.last_epoch < self.anneal_steps:
            # Annealing phase
            progress = self.last_epoch / self.anneal_steps
            
            if self.anneal_strategy == 'cos':
                # Cosine annealing
                lr = self.initial_lr + (self.max_lr - self.initial_lr) * \
                     (1 - math.cos(math.pi * progress)) / 2
            else:
                # Linear annealing
                lr = self.initial_lr + (self.max_lr - self.initial_lr) * progress
        else:
            # Cool down phase
            progress = (self.last_epoch - self.anneal_steps) / self.cool_down_steps
            
            if self.anneal_strategy == 'cos':
                # Cosine cool down
                lr = self.final_lr + (self.max_lr - self.final_lr) * \
                     (1 + math.cos(math.pi * progress)) / 2
            else:
                # Linear cool down
                lr = self.max_lr + (self.final_lr - self.max_lr) * progress
        
        return [lr for _ in self.base_lrs]

class ReduceLROnPlateauWithWarmup(_LRScheduler):
    """Reduce LR on plateau with initial warmup"""
    
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 warmup_epochs: int,
                 mode: str = 'min',
                 factor: float = 0.1,
                 patience: int = 10,
                 threshold: float = 1e-4,
                 cooldown: int = 0,
                 min_lr: float = 1e-6,
                 eps: float = 1e-8,
                 verbose: bool = False):
        
        self.warmup_epochs = warmup_epochs
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.threshold = threshold
        self.cooldown = cooldown
        self.min_lr = min_lr
        self.eps = eps
        self.verbose = verbose
        
        self.cooldown_counter = 0
        self.wait = 0
        self.best = None
        self.num_bad_epochs = 0
        
        self._reset()
        super().__init__(optimizer)
    
    def _reset(self):
        """Reset internal state"""
        self.best = None
        self.cooldown_counter = 0
        self.wait = 0
        self.num_bad_epochs = 0
    
    def step(self, metrics, epoch=None):
        current = float(metrics)
        
        if epoch is None:
            epoch = self.last_epoch + 1
        
        self.last_epoch = epoch
        
        # Warmup phase
        if epoch < self.warmup_epochs:
            progress = epoch / self.warmup_epochs
            lr = self.min_lr + (self.base_lrs[0] - self.min_lr) * progress
            for param_group, lr_val in zip(self.optimizer.param_groups, [lr]):
                param_group['lr'] = lr_val
            return
        
        # Reduce on plateau logic
        if self.is_better(current, self.best):
            self.best = current
            self.wait = 0
            self.num_bad_epochs = 0
        else:
            self.wait += 1
            self.num_bad_epochs += 1
        
        in_cooldown = self.cooldown_counter > 0
        
        if not in_cooldown and self.num_bad_epochs > self.patience:
            self._reduce_lr(epoch)
            self.cooldown_counter = self.cooldown
            self.num_bad_epochs = 0
        
        if in_cooldown:
            self.cooldown_counter -= 1
    
    def _reduce_lr(self, epoch):
        for i, param_group in enumerate(self.optimizer.param_groups):
            old_lr = float(param_group['lr'])
            new_lr = max(old_lr * self.factor, self.min_lr)
            
            if old_lr - new_lr > self.eps:
                param_group['lr'] = new_lr
                if self.verbose:
                    print(f'Epoch {epoch}: reducing learning rate '
                          f'of group {i} to {new_lr:.4e}.')
    
    def is_better(self, a, best):
        if self.mode == 'min':
            return a < best - self.threshold
        else:
            return a > best + self.threshold

class GradualWarmupScheduler(_LRScheduler):
    """Gradual warmup scheduler"""
    
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 multiplier: float,
                 total_epoch: int,
                 after_scheduler: Optional[_LRScheduler] = None):
        
        self.multiplier = multiplier
        self.total_epoch = total_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        
        super().__init__(optimizer)
    
    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.after_scheduler.base_lrs = [
                        base_lr * self.multiplier for base_lr in self.base_lrs
                    ]
                    self.finished = True
                return self.after_scheduler.get_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]
        
        return [
            base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.)
            for base_lr in self.base_lrs
        ]
    
    def step(self, epoch=None, metrics=None):
        if self.finished and self.after_scheduler:
            if metrics is None:
                self.after_scheduler.step(epoch)
            else:
                self.after_scheduler.step(metrics, epoch)
        else:
            return super().step(epoch)

class AdaptiveLearningRate:
    """Adaptive learning rate based on gradient statistics"""
    
    def __init__(self,
                 optimizer: torch.optim.Optimizer,
                 init_lr: float,
                 grad_clip: float = 1.0,
                 momentum: float = 0.9,
                 update_freq: int = 100):
        
        self.optimizer = optimizer
        self.init_lr = init_lr
        self.grad_clip = grad_clip
        self.momentum = momentum
        self.update_freq = update_freq
        
        # Gradient statistics
        self.grad_norms = []
        self.step_count = 0
        
        # Current learning rate
        self.current_lr = init_lr
    
    def step(self):
        """Update learning rate based on gradient statistics"""
        self.step_count += 1
        
        if self.step_count % self.update_freq == 0:
            self._update_lr()
    
    def _update_lr(self):
        """Update learning rate based on gradient norm statistics"""
        if not self.grad_norms:
            return
        
        # Compute statistics
        mean_grad_norm = np.mean(self.grad_norms)
        std_grad_norm = np.std(self.grad_norms)
        
        # Adjust learning rate based on gradient stability
        if std_grad_norm / (mean_grad_norm + 1e-8) > 2.0:
            # Unstable gradients, reduce LR
            new_lr = self.current_lr * 0.5
        elif mean_grad_norm < self.grad_clip * 0.1:
            # Small gradients, increase LR
            new_lr = self.current_lr * 1.1
        elif mean_grad_norm > self.grad_clip * 2.0:
            # Large gradients, reduce LR
            new_lr = self.current_lr * 0.8
        else:
            # Stable gradients, maintain LR
            new_lr = self.current_lr
        
        # Apply bounds
        new_lr = max(new_lr, self.init_lr * 0.01)
        new_lr = min(new_lr, self.init_lr * 10.0)
        
        # Update optimizer
        if abs(new_lr - self.current_lr) > 1e-6:
            self.current_lr = new_lr
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = new_lr
        
        # Reset statistics
        self.grad_norms = []
    
    def record_grad_norm(self, grad_norm: float):
        """Record gradient norm for statistics"""
        self.grad_norms.append(grad_norm)
        
        # Keep only recent gradients
        if len(self.grad_norms) > 100:
            self.grad_norms.pop(0)

def create_scheduler(scheduler_name: str, optimizer: torch.optim.Optimizer, **kwargs) -> _LRScheduler:
    """Factory function to create scheduler by name"""
    
    scheduler_registry = {
        'cosine_warmup': CosineWithWarmup,
        'onecycle': OneCycleLR,
        'plateau_warmup': ReduceLROnPlateauWithWarmup,
        'gradual_warmup': GradualWarmupScheduler,
    }
    
    if scheduler_name not in scheduler_registry:
        raise ValueError(f"Unknown scheduler: {scheduler_name}. "
                        f"Available: {list(scheduler_registry.keys())}")
    
    return scheduler_registry[scheduler_name](optimizer, **kwargs)

def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate from optimizer"""
    return optimizer.param_groups[0]['lr']

def set_learning_rate(optimizer: torch.optim.Optimizer, lr: float):
    """Set learning rate for optimizer"""
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

class LearningRateMonitor:
    """Monitor and log learning rate changes"""
    
    def __init__(self, optimizer: torch.optim.Optimizer):
        self.optimizer = optimizer
        self.history = []
    
    def record(self, epoch: int, step: int = 0):
        """Record current learning rate"""
        lr = get_learning_rate(self.optimizer)
        self.history.append({
            'epoch': epoch,
            'step': step,
            'lr': lr,
            'timestamp': time.time()
        })
    
    def plot(self, save_path: Optional[str] = None):
        """Plot learning rate history"""
        if not self.history:
            return
        
        import matplotlib.pyplot as plt
        
        epochs = [h['epoch'] + h['step'] / 1000 for h in self.history]
        lrs = [h['lr'] for h in self.history]
        
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, lrs, 'b-', linewidth=2)
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
    
    def get_summary(self) -> Dict:
        """Get summary statistics"""
        if not self.history:
            return {}
        
        lrs = [h['lr'] for h in self.history]
        
        return {
            'min_lr': min(lrs),
            'max_lr': max(lrs),
            'mean_lr': np.mean(lrs),
            'final_lr': lrs[-1],
            'total_steps': len(self.history)
        }