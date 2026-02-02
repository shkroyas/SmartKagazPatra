import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import torch.optim as optim
from tqdm import tqdm
import os
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import Dict, Tuple, Optional
from evaluation.metrices import compute_cer

class DAN_Trainer:
    """Trainer for Segmentation-Free Document Attention Network"""
    
    def __init__(self,
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 config: Dict,
                 idx_to_char: Dict[int, str]):
        
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.idx_to_char = idx_to_char
        
        # Setup device - GPU only
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is not available! This model requires a NVIDIA GPU.\n"
                "Please ensure:\n"
                "1. NVIDIA GPU drivers are installed\n"
                "2. PyTorch with CUDA support is installed:\n"
                "   pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision torchaudio"
            )
        
        self.device = torch.device('cuda')
        print(f"\n{'='*60}")
        print(f"DEVICE CONFIGURATION")
        print(f"{'='*60}")
        print(f"Selected device: {self.device}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"Moving model to GPU...")
        self.model.to(self.device)
        print(f"Model is on: {next(self.model.parameters()).device}")
        print(f"{'='*60}\n")
        
        # Training components
        self.criterion = nn.CrossEntropyLoss(
            ignore_index=2,  # Ignore padding index
            label_smoothing=0.1
        )
        
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=float(config.get('learning_rate', 1e-4)),
            weight_decay=float(config.get('weight_decay', 0.01))
        )
        
        # Scheduler with warmup
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training
        self.scaler = GradScaler(enabled=config.get('mixed_precision', True))
        
        # Gradient clipping
        self.grad_clip = float(config.get('gradient_clip', 1.0))
        
        # Logging
        self.writer = SummaryWriter(
            log_dir=os.path.join('runs', datetime.now().strftime('%Y%m%d_%H%M%S'))
        )
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.best_val_cer = float('inf')
        
        # Create checkpoint directory
        self.checkpoint_dir = 'checkpoints'
        os.makedirs(self.checkpoint_dir, exist_ok=True)
    
    def _create_scheduler(self):
        """Create learning rate scheduler with warmup"""
        warmup_epochs = int(self.config.get('warmup_epochs', 5))
        total_epochs = int(self.config.get('total_epochs', 100))
        
        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                # Linear warmup
                return float(epoch) / float(max(1, warmup_epochs))
            else:
                # Cosine decay
                progress = float(epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
                return 0.5 * (1.0 + np.cos(np.pi * progress))
        
        return optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        total_tokens = 0
        correct_tokens = 0
        
        pbar = tqdm(self.train_loader, desc=f'Training Epoch {self.current_epoch}')
        
        for batch_idx, batch in enumerate(pbar):
            # Move batch to device
            images = batch['image'].to(self.device)
            sequences = batch['sequence'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            
            # Log GPU info at start of first batch
            if self.current_epoch == 0 and batch_idx == 0:
                print(f"\n{'='*60}")
                print(f"BATCH 0 DEVICE CHECK")
                print(f"{'='*60}")
                print(f"Trainer device: {self.device}")
                print(f"Model device: {next(self.model.parameters()).device}")
                print(f"Input images device: {images.device}")
                print(f"Input sequences device: {sequences.device}")
                print(f"{'='*60}\n")
            
            # Create input and target sequences
            # Input: all tokens except last, Target: all tokens except first
            input_seq = sequences[:, :-1]
            target_seq = sequences[:, 1:]
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            with autocast(enabled=self.config.get('mixed_precision', True)):
                logits = self.model(images, input_seq, attention_mask[:, :-1])
                
                # Reshape for loss computation
                batch_size, seq_len, vocab_size = logits.shape
                logits_flat = logits.reshape(-1, vocab_size)
                target_flat = target_seq.reshape(-1)
                
                # Compute loss
                loss = self.criterion(logits_flat, target_flat)
            
            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()
            
            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), self.grad_clip
            )
            
            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Update learning rate
            self.scheduler.step()
            
            # Compute accuracy
            with torch.no_grad():
                predictions = logits_flat.argmax(dim=-1)
                mask = target_flat != 2  # Ignore padding
                correct = (predictions[mask] == target_flat[mask]).sum().item()
                total = mask.sum().item()
                
                correct_tokens += correct
                total_tokens += total
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': correct / max(total, 1),
                'lr': self.optimizer.param_groups[0]['lr']
            })
            
            # Log to TensorBoard
            global_step = self.current_epoch * len(self.train_loader) + batch_idx
            self.writer.add_scalar('train/batch_loss', loss.item(), global_step)
            self.writer.add_scalar('train/learning_rate', 
                                 self.optimizer.param_groups[0]['lr'], 
                                 global_step)
        
        # Compute epoch metrics
        avg_loss = total_loss / len(self.train_loader)
        token_accuracy = correct_tokens / max(total_tokens, 1)
        
        return {
            'loss': avg_loss,
            'token_accuracy': token_accuracy
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        total_tokens = 0
        correct_tokens = 0
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc='Validation')
            
            for batch in pbar:
                # Move batch to device
                images = batch['image'].to(self.device)
                sequences = batch['sequence'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Create input and target sequences
                input_seq = sequences[:, :-1]
                target_seq = sequences[:, 1:]
                
                # Forward pass
                with autocast(enabled=self.config.get('mixed_precision', True)):
                    logits = self.model(images, input_seq, attention_mask[:, :-1])
                    
                    # Reshape for loss computation
                    batch_size, seq_len, vocab_size = logits.shape
                    logits_flat = logits.reshape(-1, vocab_size)
                    target_flat = target_seq.reshape(-1)
                    
                    # Compute loss
                    loss = self.criterion(logits_flat, target_flat)
                
                # Compute accuracy
                predictions = logits_flat.argmax(dim=-1)
                mask = target_flat != 2  # Ignore padding
                correct = (predictions[mask] == target_flat[mask]).sum().item()
                total = mask.sum().item()
                
                correct_tokens += correct
                total_tokens += total
                total_loss += loss.item()
                
                # Store for CER/WER computation
                all_predictions.extend(predictions[mask].cpu().numpy())
                all_targets.extend(target_flat[mask].cpu().numpy())
                
                pbar.set_postfix({
                    'loss': loss.item(),
                    'acc': correct / max(total, 1)
                })
        
        # Compute metrics
        avg_loss = total_loss / max(len(self.val_loader), 1)
        token_accuracy = correct_tokens / max(total_tokens, 1)

        # Decode predictions/targets to text for CER
        def _seqs_to_texts(seqs):
            texts = []
            current_seq = []
            for idx in seqs:
                idx = int(idx)
                if idx in self.idx_to_char:
                    ch = self.idx_to_char[idx]
                    # Skip special tokens
                    if ch in ('<SOS>', '<EOS>', '<PAD>'):
                        continue
                    if ch == '<NL>':
                        if current_seq:
                            texts.append(''.join(current_seq))
                            current_seq = []
                    elif ch == '<NP>':
                        if current_seq:
                            texts.append(''.join(current_seq))
                            current_seq = []
                    else:
                        current_seq.append(ch)
            if current_seq:
                texts.append(''.join(current_seq))
            return texts

        try:
            pred_texts = _seqs_to_texts(all_predictions)
            target_texts = _seqs_to_texts(all_targets)
            cer = compute_cer(pred_texts, target_texts) if pred_texts and target_texts else 0.0
        except Exception as e:
            print(f"Warning: CER computation failed: {e}")
            cer = 0.0

        return {
            'loss': avg_loss,
            'token_accuracy': token_accuracy,
            'cer': cer
        }
    def train(self, num_epochs: int):
        """Main training loop"""
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            print(f"\n{'='*50}")
            print(f"Epoch {epoch + 1}/{num_epochs}")
            print(f"{'='*50}")
            
            # Train for one epoch
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Log metrics
            self._log_metrics(train_metrics, val_metrics)
            
            # Save checkpoint
            self._save_checkpoint(val_metrics)
            
            # Print epoch summary
            print(f"\nEpoch {epoch + 1} Summary:")
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['token_accuracy']:.4f}")
            print(f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"Val Acc: {val_metrics['token_accuracy']:.4f}, "
                  f"Val CER: {val_metrics['cer']:.4f}")
    
    def _log_metrics(self, train_metrics: Dict, val_metrics: Dict):
        """Log metrics to TensorBoard"""
        self.writer.add_scalar('train/epoch_loss', train_metrics['loss'], self.current_epoch)
        self.writer.add_scalar('train/epoch_accuracy', train_metrics['token_accuracy'], self.current_epoch)
        
        self.writer.add_scalar('val/loss', val_metrics['loss'], self.current_epoch)
        self.writer.add_scalar('val/accuracy', val_metrics['token_accuracy'], self.current_epoch)
        self.writer.add_scalar('val/cer', val_metrics['cer'], self.current_epoch)
        
        # Log sample predictions
        if self.current_epoch % 5 == 0:
            self._log_sample_predictions()
    
    def _log_sample_predictions(self):
        """Log sample predictions to TensorBoard"""
        self.model.eval()
        with torch.no_grad():
            # Get a batch from validation set
            batch = next(iter(self.val_loader))
            images = batch['image'][:4].to(self.device)
            
            # Generate predictions
            predictions = self.model.generate(images, max_length=100)
            
            # Decode predictions
            # This assumes you have access to the dataset's idx_to_char mapping
            # In practice, you would need to pass this to the trainer
            pass
    
    def _save_checkpoint(self, val_metrics: Dict):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'val_loss': val_metrics['loss'],
            'val_cer': val_metrics['cer'],
            'config': self.config
        }
        
        # Regular checkpoint
        checkpoint_path = os.path.join(
            self.checkpoint_dir, 
            f'checkpoint_epoch_{self.current_epoch}.pt'
        )
        torch.save(checkpoint, checkpoint_path)
        
        # Best checkpoint (based on CER)
        if val_metrics['cer'] < self.best_val_cer:
            self.best_val_cer = val_metrics['cer']
            best_checkpoint_path = os.path.join(
                self.checkpoint_dir, 
                'best_model.pt'
            )
            torch.save(checkpoint, best_checkpoint_path)
            print(f"Saved best model with CER: {self.best_val_cer:.4f}")