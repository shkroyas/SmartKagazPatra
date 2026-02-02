#!/usr/bin/env python3
"""
Main evaluation script for Segmentation-Free Nepali OCR
"""

import argparse
import yaml
import torch
import json
import os
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from torch.utils.data import DataLoader

from models.dan import SegmentationFreeDAN
from datasets.nepali_dataset import HandwrittenNepaliDataset
from evaluation.metrices import NepaliOCR_Metrics, compute_cer
from evaluation.confusion_matrix import NepaliConfusionMatrix, create_character_error_analysis
from utils.text_utils import VocabularyBuilder

def evaluate_model(model: torch.nn.Module,
                  dataset: HandwrittenNepaliDataset,
                  device: torch.device,
                  config: Dict) -> Dict[str, float]:
    """Evaluate model on dataset"""
    
    model.eval()
    metrics = NepaliOCR_Metrics(dataset.idx_to_char, dataset.char_to_idx)
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.get('val_batch_size', 4),
        shuffle=False,
        num_workers=config.get('num_workers', 4),
        collate_fn=lambda x: x  # Custom collate needed
    )
    
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for batch in dataloader:
            # Process batch
            images = torch.stack([item['image'] for item in batch]).to(device)
            targets = torch.stack([item['sequence'] for item in batch])
            masks = torch.stack([item['attention_mask'] for item in batch])
            
            # Generate predictions
            predictions = model.generate(
                images,
                max_length=config.get('max_seq_length', 512),
                beam_size=config.get('beam_size', 5)
            )
            
            # Update metrics
            metrics.update(predictions, targets, masks)
            
            # Store for detailed analysis
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
    
    # Compute all metrics
    evaluation_metrics = metrics.compute_all_metrics()
    
    # Create confusion matrix
    confusion_matrix = NepaliConfusionMatrix(
        dataset.idx_to_char, dataset.char_to_idx,
        normalize=True, include_special_tokens=False
    )
    
    # Update confusion matrix
    for pred_seq, target_seq in zip(all_predictions, all_targets):
        confusion_matrix.update(
            torch.tensor(pred_seq),
            torch.tensor(target_seq)
        )
    
    # Get confusion matrix metrics
    cm_metrics = confusion_matrix.compute_metrics()
    evaluation_metrics.update(cm_metrics)
    
    # Get detailed error analysis
    error_analysis = create_character_error_analysis(
        all_predictions, all_targets, dataset.idx_to_char
    )
    
    evaluation_metrics['error_analysis'] = error_analysis
    
    return evaluation_metrics

def main():
    parser = argparse.ArgumentParser(description='Evaluate Nepali OCR Model')
    parser.add_argument('--model', type=str, required=True, 
                       help='Path to model checkpoint')
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--vocab', type=str, required=True,
                       help='Path to vocabulary file')
    parser.add_argument('--output', type=str, default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to evaluate on')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Load vocabulary
    vocab_builder = VocabularyBuilder.load(args.vocab)
    
    # Create dataset
    dataset = HandwrittenNepaliDataset(
        image_dir=os.path.join(args.data_dir, args.split, 'Images'),
        annotation_dir=os.path.join(args.data_dir, args.split, 'Annotations'),
        vocab_path=args.vocab,
        max_seq_len=config['model']['decoder']['max_seq_length'],
        height=config['data']['image_height'],
        max_width=config['data']['max_image_width'],
        is_training=False
    )
    
    # Load model
    model = SegmentationFreeDAN(
        encoder_backbone=config['model']['encoder']['backbone'],
        encoder_pretrained=False,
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
        vocab_size=len(vocab_builder.char_to_idx),
        use_unicode_safe=config['model']['head']['use_unicode_safe']
    )
    
    # Load checkpoint
    checkpoint = torch.load(args.model, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    print(f"Evaluating model on {args.split} split...")
    
    # Evaluate model
    metrics = evaluate_model(model, dataset, device, config['training'])
    
    # Print summary
    print("\n" + "="*80)
    print("EVALUATION RESULTS")
    print("="*80)
    
    for metric_name, metric_value in metrics.items():
        if metric_name != 'error_analysis':
            print(f"{metric_name.replace('_', ' ').title():<30}: {metric_value:.4f}")
    
    # Save results
    results_file = os.path.join(args.output, f'evaluation_{args.split}.json')
    
    # Convert numpy types to Python types for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, (np.integer, np.floating)):
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(item) for item in obj]
        else:
            return obj
    
    serializable_metrics = convert_to_serializable(metrics)
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(serializable_metrics, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to {results_file}")
    
    # Create confusion matrix visualization
    confusion_matrix = NepaliConfusionMatrix(
        dataset.idx_to_char, dataset.char_to_idx,
        normalize=True, include_special_tokens=False
    )
    
    # We need to re-run predictions to build confusion matrix
    # For simplicity, we'll just create a simple confusion matrix
    # In practice, you would want to run predictions again or store them
    
    print("\nEvaluation completed!")

if __name__ == '__main__':
    main()