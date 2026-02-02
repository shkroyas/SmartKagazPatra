import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from .encoder import HandwritingAwareEncoder
from .positional_encoding import Learnable2DPositionalEncoding
from .document_attention_decoder import SegmentationFreeDocumentDecoder

class SegmentationFreeDAN(nn.Module):
    """
    Segmentation-Free Document Attention Network for Handwritten Nepali OCR
    """
    
    def __init__(self,
                 encoder_backbone: str = 'convnext_tiny',
                 encoder_pretrained: bool = True,
                 encoder_output_channels: int = 512,
                 pos_embedding_dim: int = 512,
                 pos_max_height: int = 64,
                 pos_max_width: int = 256,
                 decoder_hidden_dim: int = 512,
                 decoder_num_layers: int = 6,
                 decoder_num_heads: int = 8,
                 decoder_ff_dim: int = 2048,
                 decoder_dropout: float = 0.1,
                 decoder_max_seq_length: int = 1024,
                 vocab_size: int = 256,
                 use_unicode_safe: bool = True):
        super().__init__()
        
        # Components
        self.encoder = HandwritingAwareEncoder(
            backbone=encoder_backbone,
            pretrained=encoder_pretrained,
            output_channels=encoder_output_channels,
            freeze_backbone=False
        )
        
        self.positional_encoding = Learnable2DPositionalEncoding(
            embedding_dim=pos_embedding_dim,
            max_height=pos_max_height,
            max_width=pos_max_width,
            dropout=decoder_dropout
        )
        
        self.decoder = SegmentationFreeDocumentDecoder(
            hidden_dim=decoder_hidden_dim,
            num_layers=decoder_num_layers,
            num_heads=decoder_num_heads,
            ff_dim=decoder_ff_dim,
            dropout=decoder_dropout,
            max_seq_length=decoder_max_seq_length
        )
        
        # Nepali character classification head
        self.char_head = NepaliCharacterHead(
            hidden_dim=decoder_hidden_dim,
            vocab_size=vocab_size,
            use_unicode_safe=use_unicode_safe
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize model weights"""
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
    
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """Encode document images to feature maps"""
        features = self.encoder(images)
        features = self.positional_encoding(features)
        return features
    
    def decode(self, 
               features: torch.Tensor,
               tgt_seq: torch.Tensor,
               tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Decode sequence from document features"""
        decoder_outputs = self.decoder(tgt_seq, features, tgt_mask)
        return decoder_outputs
    
    def forward(self, 
                images: torch.Tensor,
                tgt_seq: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Full forward pass
        Args:
            images: Document images of shape (B, 3, H, W)
            tgt_seq: Target sequences of shape (B, T)
            tgt_mask: Target padding mask of shape (B, T)
        Returns:
            Character logits of shape (B, T, vocab_size)
        """
        # Encode document
        features = self.encode(images)
        
        # Decode sequence
        decoder_outputs = self.decode(features, tgt_seq, tgt_mask)
        
        # Predict characters
        logits = self.char_head(decoder_outputs)
        
        return logits
    
    @torch.no_grad()
    def generate(self,
                 images: torch.Tensor,
                 max_length: int = 1024,
                 beam_size: int = 5,
                 temperature: float = 1.0) -> torch.Tensor:
        """
        Generate text from document images using beam search
        Args:
            images: Document images of shape (B, 3, H, W)
            max_length: Maximum sequence length to generate
            beam_size: Beam size for beam search
            temperature: Sampling temperature
        Returns:
            Generated sequences of shape (B, max_length)
        """
        batch_size = images.shape[0]
        device = images.device
        
        # Encode document
        features = self.encode(images)
        memory_flat = self.decoder.flatten_memory(features)
        
        # Initialize beams
        beams = [{
            'sequence': torch.tensor([[self.char_head.sos_token_id]], device=device),
            'score': 0.0,
            'hidden': None
        } for _ in range(batch_size * beam_size)]
        
        # Expand features for beam search
        features_expanded = features.repeat_interleave(beam_size, dim=0)
        memory_flat_expanded = memory_flat.repeat_interleave(beam_size, dim=0)
        
        for step in range(max_length):
            all_candidates = []
            
            for beam in beams:
                if beam['sequence'][0, -1] == self.char_head.eos_token_id:
                    # Completed sequence
                    all_candidates.append(beam)
                    continue
                
                # Get current sequence
                current_seq = beam['sequence']
                
                # Decode next token
                decoder_output = self.decoder(current_seq, features_expanded[:len(current_seq)])
                logits = self.char_head(decoder_output[:, -1:, :]) / temperature
                
                # Get top-k candidates
                scores = F.log_softmax(logits, dim=-1)
                topk_scores, topk_indices = scores.topk(beam_size, dim=-1)
                
                for i in range(beam_size):
                    candidate_seq = torch.cat([
                        current_seq,
                        topk_indices[:, :, i]
                    ], dim=-1)
                    
                    candidate_score = beam['score'] + topk_scores[:, :, i].item()
                    
                    all_candidates.append({
                        'sequence': candidate_seq,
                        'score': candidate_score,
                        'hidden': None
                    })
            
            # Select top beams
            beams = sorted(all_candidates, key=lambda x: x['score'], reverse=True)[:beam_size]
            
            # Check if all beams have EOS
            if all(beam['sequence'][0, -1] == self.char_head.eos_token_id for beam in beams):
                break
        
        # Get best beam for each batch item
        best_sequences = []
        for i in range(batch_size):
            batch_beams = beams[i * beam_size:(i + 1) * beam_size]
            best_beam = max(batch_beams, key=lambda x: x['score'])
            best_sequences.append(best_beam['sequence'])
        
        return torch.stack(best_sequences)

class NepaliCharacterHead(nn.Module):
    """Character classification head for Nepali handwritten text"""
    
    def __init__(self, 
                 hidden_dim: int = 512,
                 vocab_size: int = 256,
                 use_unicode_safe: bool = True):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.use_unicode_safe = use_unicode_safe
        
        # Character classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LayerNorm(hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim * 2, vocab_size)
        )
        
        # Special tokens
        self.sos_token_id = 0  # Should match vocabulary
        self.eos_token_id = 1
        self.pad_token_id = 2
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through classification head"""
        return self.classifier(x)