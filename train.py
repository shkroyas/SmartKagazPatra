#!/usr/bin/env python3
"""
Main training script with progress monitoring
"""

import argparse
import yaml
import torch
import os
import time
from pathlib import Path
from datetime import datetime

from models.dan import SegmentationFreeDAN
from datasets.nepali_dataset import HandwrittenNepaliDataset
from training.trainer import DAN_Trainer
from utils.text_utils import VocabularyBuilder

def collate_fn_dynamic(batch):
    """Dynamic batching - must be at module level for pickling on Windows"""
    images = [item['image'] for item in batch]
    sequences = [item['sequence'] for item in batch]
    attention_masks = [item['attention_mask'] for item in batch]
    image_names = [item['image_name'] for item in batch]
    
    # Stack images
    images = torch.stack(images, dim=0)
    
    # Pad sequences
    max_seq_len = max(seq.shape[0] for seq in sequences)
    padded_sequences = []
    padded_masks = []
    
    for seq, mask in zip(sequences, attention_masks):
        pad_len = max_seq_len - seq.shape[0]
        if pad_len > 0:
            padded_seq = torch.cat([seq, torch.zeros(pad_len, dtype=torch.long)], dim=0)
            padded_mask = torch.cat([mask, torch.zeros(pad_len)], dim=0)
        else:
            padded_seq = seq[:max_seq_len]
            padded_mask = mask[:max_seq_len]
        padded_sequences.append(padded_seq)
        padded_masks.append(padded_mask)
    
    sequences = torch.stack(padded_sequences, dim=0)
    attention_masks = torch.stack(padded_masks, dim=0)
    
    return {
        'image': images,
        'sequence': sequences,
        'attention_mask': attention_masks,
        'image_name': image_names
    }

def check_gpu():
    """Check GPU availability and print info"""
    print("="*60)
    print("HARDWARE CHECK")
    print("="*60)
    
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        print(f"✅ CUDA is available!")
        print(f"   GPU Count: {gpu_count}")
        
        for i in range(gpu_count):
            gpu_name = torch.cuda.get_device_name(i)
            memory = torch.cuda.get_device_properties(i).total_memory / 1e9
            print(f"   GPU {i}: {gpu_name} ({memory:.1f} GB)")
    else:
        print("⚠️  CUDA is not available. Training on CPU will be slow.")
        print("   Consider using Google Colab or a machine with GPU.")
    
    print()

def check_data(data_dir: str):
    """Check data availability"""
    print("="*60)
    print("DATA CHECK")
    print("="*60)
    
    data_dir = Path(data_dir)
    
    splits = ["train", "val", "test"]
    
    for split in splits:
        images_dir = data_dir / split / "Images"
        ann_dir = data_dir / split / "Annotations"
        
        if images_dir.exists() and ann_dir.exists():
            image_count = len(list(images_dir.glob("*")))
            ann_count = len(list(ann_dir.glob("*.txt")))
            
            print(f"{split.upper():<10}: {image_count} images, {ann_count} annotations")
            
            if image_count != ann_count:
                print(f"   ⚠️  Warning: Mismatch in image/annotation count!")
        else:
            print(f"{split.upper():<10}: ❌ Directory not found")
    
    print()

def setup_experiment(config_path: str, data_dir: str, vocab_path: str):
    """Setup training experiment"""
    
    print("="*60)
    print("EXPERIMENT SETUP")
    print("="*60)
    
    # Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    print(f"Configuration loaded from: {config_path}")
    
    # Check vocabulary
    if not os.path.exists(vocab_path):
        print(f"❌ Vocabulary file not found: {vocab_path}")
        print("   Please run: python build_vocabulary.py")
        return None
    
    # Load vocabulary
    vocab_builder = VocabularyBuilder.load(vocab_path)
    
    # Update vocab size in config
    vocab_size = len(vocab_builder.char_to_idx)
    config['model']['head']['vocab_size'] = vocab_size
    print(f"Vocabulary size: {vocab_size}")
    
    # Create model
    print("\nCreating model...")
    model = SegmentationFreeDAN(
        encoder_backbone=config['model']['encoder']['backbone'],
        encoder_pretrained=config['model']['encoder']['pretrained'],
        encoder_output_channels=config['model']['encoder']['output_channels'],
        pos_embedding_dim=config['model']['positional_encoding']['embedding_dim'],
        pos_max_height=config['model']['positional_encoding']['max_height'],
        pos_max_width=config['model']['positional_encoding']['max_width'],
        decoder_hidden_dim=config['model']['decoder']['hidden_dim'],
        decoder_num_layers=config['model']['decoder']['num_layers'],
        decoder_num_heads=config['model']['decoder']['num_heads'],
        decoder_ff_dim=config['model']['decoder']['ff_dim'],
        decoder_dropout=config['model']['decoder']['dropout'],
        decoder_max_seq_length=config['model']['decoder']['max_seq_length'],
        vocab_size=vocab_size,
        use_unicode_safe=config['model']['head']['use_unicode_safe']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Model created successfully!")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create datasets
    print("\nCreating datasets...")
    
    train_dataset = HandwrittenNepaliDataset(
        image_dir=os.path.join(data_dir, 'train', 'Images'),
        annotation_dir=os.path.join(data_dir, 'train', 'Annotations'),
        vocab_path=vocab_path,
        max_seq_len=config['model']['decoder']['max_seq_length'],
        height=config['data']['image_height'],
        max_width=config['data']['max_image_width'],
        is_training=True
    )
    
    val_dataset = HandwrittenNepaliDataset(
        image_dir=os.path.join(data_dir, 'val', 'Images'),
        annotation_dir=os.path.join(data_dir, 'val', 'Annotations'),
        vocab_path=vocab_path,
        max_seq_len=config['model']['decoder']['max_seq_length'],
        height=config['data']['image_height'],
        max_width=config['data']['max_image_width'],
        is_training=False
    )
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create data loaders
    from torch.utils.data import DataLoader
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
        collate_fn=collate_fn_dynamic
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['val_batch_size'],
        shuffle=False,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
        collate_fn=collate_fn_dynamic
    )
    
    print(f"Training batches per epoch: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    return {
        'model': model,
        'train_loader': train_loader,
        'val_loader': val_loader,
        'config': config,
        'vocab_builder': vocab_builder
    }

def main():
    """Main training function"""
    
    parser = argparse.ArgumentParser(description='Train Nepali Handwritten OCR Model')
    parser.add_argument('--data_dir', type=str, default='./dataset',
                       help='Path to dataset directory')
    parser.add_argument('--vocab_path', type=str, default='vocab.json',
                       help='Path to vocabulary file')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to training configuration')
    parser.add_argument('--model_config', type=str, default='configs/model_config.yaml',
                       help='Path to model configuration')
    parser.add_argument('--num_epochs', type=int, default=None,
                       help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size for training')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    print("="*60)
    print("NEPALI HANDWRITTEN OCR - TRAINING SYSTEM")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()
    
    # Step 1: Check hardware
    check_gpu()
    
    # Step 2: Check data
    check_data(args.data_dir)
    
    # Step 3: Setup experiment
    print("="*60)
    print("SETTING UP EXPERIMENT")
    print("="*60)
    
    setup_result = setup_experiment(
        config_path=args.model_config,
        data_dir=args.data_dir,
        vocab_path=args.vocab_path
    )
    
    if setup_result is None:
        print("❌ Experiment setup failed!")
        return
    
    model = setup_result['model']
    train_loader = setup_result['train_loader']
    val_loader = setup_result['val_loader']
    config = setup_result['config']
    vocab_builder = setup_result['vocab_builder']
    
    # Override config if command line args provided
    if args.num_epochs is not None:
        config['training']['num_epochs'] = args.num_epochs
    if args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    
    # Step 4: Create trainer
    print("\n" + "="*60)
    print("CREATING TRAINER")
    print("="*60)
    
    trainer = DAN_Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config['training'],
        idx_to_char=vocab_builder.idx_to_char
    )
    
    # Resume from checkpoint if specified
    if args.resume and os.path.exists(args.resume):
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        trainer.model.load_state_dict(checkpoint['model_state_dict'])
        trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        trainer.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        trainer.current_epoch = checkpoint['epoch']
        trainer.best_val_cer = checkpoint['val_cer']
        print(f"Resumed from epoch {trainer.current_epoch}")
    
    # Step 5: Start training
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    
    start_time = time.time()
    
    try:
        trainer.train(config['training']['num_epochs'])
        
        print("\n" + "="*60)
        print("TRAINING COMPLETED SUCCESSFULLY! ✅")
        print("="*60)
        
        training_time = time.time() - start_time
        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        seconds = int(training_time % 60)
        
        print(f"Total training time: {hours}h {minutes}m {seconds}s")
        print(f"Best validation CER: {trainer.best_val_cer:.4f}")
        print(f"Checkpoints saved in: {trainer.checkpoint_dir}")
        print(f"TensorBoard logs: {trainer.writer.log_dir}")
        
        # Save final model
        final_model_path = os.path.join(trainer.checkpoint_dir, 'final_model.pt')
        torch.save({
            'epoch': trainer.current_epoch,
            'model_state_dict': trainer.model.state_dict(),
            'vocab_size': len(vocab_builder.char_to_idx),
            'config': config
        }, final_model_path)
        
        print(f"Final model saved to: {final_model_path}")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user!")
        print("Current model state has been saved.")
        
    except Exception as e:
        print(f"\n\n❌ Training failed with error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        # Close TensorBoard writer
        trainer.writer.close()
        print(f"\nTraining session ended at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

if __name__ == "__main__":
    main()