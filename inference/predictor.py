import torch
import torch.nn.functional as F
from typing import List, Tuple, Dict
import os
from PIL import Image
import numpy as np
from tqdm import tqdm
import json

class DAN_Predictor:
    """Inference module for Segmentation-Free DAN"""
    
    def __init__(self, 
                 model_path: str,
                 vocab_path: str,
                 config_path: str,
                 device: str = 'cuda'):
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        # Load configuration
        with open(config_path, 'r') as f:
            import yaml
            self.config = yaml.safe_load(f)
        
        # Load vocabulary
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab_data = json.load(f)
            self.idx_to_char = vocab_data['idx_to_char']
            self.char_to_idx = vocab_data['char_to_idx']
        
        # Load model
        from models.dan import SegmentationFreeDAN
        self.model = SegmentationFreeDAN(
            encoder_backbone=self.config['model']['encoder']['backbone'],
            encoder_pretrained=False,
            encoder_output_channels=self.config['model']['encoder']['output_channels'],
            pos_embedding_dim=self.config['model']['positional_encoding']['embedding_dim'],
            pos_max_height=self.config['model']['positional_encoding']['max_height'],
            pos_max_width=self.config['model']['positional_encoding']['max_width'],
            decoder_hidden_dim=self.config['model']['decoder']['hidden_dim'],
            decoder_num_layers=self.config['model']['decoder']['num_layers'],
            decoder_num_heads=self.config['model']['decoder']['num_heads'],
            decoder_ff_dim=self.config['model']['decoder']['ff_dim'],
            decoder_dropout=self.config['model']['decoder']['dropout'],
            decoder_max_seq_length=self.config['model']['decoder']['max_seq_length'],
            vocab_size=len(self.char_to_idx),
            use_unicode_safe=self.config['model']['head']['use_unicode_safe']
        )
        
        # Load model weights
        checkpoint = torch.load(model_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        # Initialize preprocessor
        from datasets.preprocessing import HandwrittenNepaliPreprocessor
        self.preprocessor = HandwrittenNepaliPreprocessor(
            height=self.config['data']['image_height'],
            max_width=self.config['data']['max_image_width']
        )
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """Preprocess a single image for inference"""
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        
        # Preprocess
        processed = self.preprocessor.preprocess(image_np)
        
        # Convert to tensor
        from datasets.preprocessing import HandwritingAugmentation
        augmenter = HandwritingAugmentation(training=False)
        image_tensor = augmenter(processed)
        
        return image_tensor.unsqueeze(0).to(self.device)
    
    def decode_sequence(self, sequence: List[int]) -> str:
        """Decode token indices to text"""
        text = []
        for idx in sequence:
            if idx in self.idx_to_char:
                char = self.idx_to_char[str(idx)]
                if char in ['<SOS>', '<EOS>', '<PAD>']:
                    continue
                elif char == '<NL>':
                    text.append('\n')
                elif char == '<NP>':
                    text.append('\n\n')
                else:
                    text.append(char)
            else:
                text.append('?')  # Unknown character
        
        return ''.join(text)
    
    def predict_single(self, image_path: str, beam_size: int = 5) -> str:
        """Predict text from a single image"""
        # Preprocess image
        image_tensor = self.preprocess_image(image_path)
        
        # Generate text
        with torch.no_grad():
            sequences = self.model.generate(
                image_tensor,
                max_length=512,
                beam_size=beam_size,
                temperature=1.0
            )
        
        # Decode sequence
        sequence = sequences[0].cpu().numpy().tolist()
        text = self.decode_sequence(sequence)
        
        return text
    
    def predict_batch(self, image_paths: List[str], output_dir: str = None) -> Dict[str, str]:
        """Predict text from multiple images"""
        results = {}
        
        for image_path in tqdm(image_paths, desc='Processing images'):
            try:
                text = self.predict_single(image_path)
                results[image_path] = text
                
                # Save to file if output directory specified
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    basename = os.path.basename(image_path).split('.')[0]
                    output_path = os.path.join(output_dir, f'{basename}.txt')
                    with open(output_path, 'w', encoding='utf-8') as f:
                        f.write(text)
                        
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results[image_path] = ""
        
        return results

def main():
    """Example usage of the predictor"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Inference for Nepali OCR')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--vocab', type=str, required=True, help='Path to vocabulary file')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--input', type=str, required=True, help='Input image or directory')
    parser.add_argument('--output', type=str, help='Output directory for text files')
    parser.add_argument('--beam_size', type=int, default=5, help='Beam size for decoding')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = DAN_Predictor(
        model_path=args.model,
        vocab_path=args.vocab,
        config_path=args.config,
        device='cuda'
    )
    
    # Get input files
    if os.path.isfile(args.input):
        image_paths = [args.input]
    elif os.path.isdir(args.input):
        image_paths = []
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            image_paths.extend(
                [os.path.join(args.input, f) for f in os.listdir(args.input) 
                 if f.lower().endswith(ext)]
            )
        image_paths.sort()
    else:
        raise ValueError(f"Input path {args.input} does not exist")
    
    # Run prediction
    results = predictor.predict_batch(image_paths, args.output)
    
    # Print results
    for image_path, text in results.items():
        print(f"\n{'-'*50}")
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Predicted text:")
        print(text)
        print(f"{'-'*50}")

if __name__ == '__main__':
    main()