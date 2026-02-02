import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple

class DocumentAttentionDecoderLayer(nn.Module):
    """Single layer of the document attention decoder"""
    
    def __init__(self, 
                 hidden_dim: int = 512,
                 num_heads: int = 8,
                 ff_dim: int = 2048,
                 dropout: float = 0.1):
        super().__init__()
        
        self.self_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, num_heads, dropout=dropout, batch_first=True
        )
        
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, hidden_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, 
                tgt: torch.Tensor,
                memory: torch.Tensor,
                tgt_mask: Optional[torch.Tensor] = None,
                tgt_key_padding_mask: Optional[torch.Tensor] = None,
                memory_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        
        # Self attention
        tgt2 = self.self_attention(
            tgt, tgt, tgt,
            attn_mask=tgt_mask,
            key_padding_mask=tgt_key_padding_mask
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm1(tgt)
        
        # Cross attention (document attention)
        tgt2 = self.cross_attention(
            tgt, memory, memory,
            key_padding_mask=memory_key_padding_mask
        )[0]
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm2(tgt)
        
        # Feed forward
        tgt2 = self.ffn(tgt)
        tgt = tgt + self.dropout(tgt2)
        tgt = self.norm3(tgt)
        
        return tgt

class SegmentationFreeDocumentDecoder(nn.Module):
    """Transformer decoder with global attention over full 2D document feature map"""
    
    def __init__(self,
                 hidden_dim: int = 512,
                 num_layers: int = 6,
                 num_heads: int = 8,
                 ff_dim: int = 2048,
                 dropout: float = 0.1,
                 max_seq_length: int = 1024):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.max_seq_length = max_seq_length
        
        # Token embeddings
        self.embedding = nn.Embedding(max_seq_length, hidden_dim)
        
        # Decoder layers
        self.layers = nn.ModuleList([
            DocumentAttentionDecoderLayer(hidden_dim, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        ])
        
        # Positional encoding for decoder sequence
        self.positional_encoding = nn.Embedding(max_seq_length, hidden_dim)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # Causal mask for autoregressive generation
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_seq_length, max_seq_length), diagonal=1).bool()
        )
    
    def flatten_memory(self, memory: torch.Tensor) -> torch.Tensor:
        """
        Flatten 2D feature map to sequence for attention
        Args:
            memory: Feature map of shape (B, C, H, W)
        Returns:
            Flattened memory of shape (B, H*W, C)
        """
        b, c, h, w = memory.shape
        # Reshape to (B, H*W, C)
        memory_flat = memory.permute(0, 2, 3, 1).contiguous().view(b, h * w, c)
        return memory_flat
    
    def forward(self,
                tgt: torch.Tensor,
                memory: torch.Tensor,
                tgt_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through the decoder
        Args:
            tgt: Target sequence of shape (B, T)
            memory: Encoder features of shape (B, C, H, W)
            tgt_key_padding_mask: Padding mask for target of shape (B, T)
        Returns:
            Decoder outputs of shape (B, T, C)
        """
        b, t = tgt.shape
        
        # Create position indices
        positions = torch.arange(t, device=tgt.device).unsqueeze(0).expand(b, -1)
        
        # Embed tokens and add positional encoding
        token_emb = self.embedding(tgt)
        pos_emb = self.positional_encoding(positions)
        x = self.dropout(token_emb + pos_emb)
        
        # Flatten memory for attention
        memory_flat = self.flatten_memory(memory)
        
        # Create memory padding mask (all zeros since we attend to all positions)
        b_mem, n_mem, _ = memory_flat.shape
        memory_key_padding_mask = torch.zeros(b_mem, n_mem, device=tgt.device).bool()
        
        # Apply causal mask for autoregressive generation
        causal_mask = self.causal_mask[:t, :t]
        
        # Pass through decoder layers
        for layer in self.layers:
            x = layer(
                x, memory_flat,
                tgt_mask=causal_mask,
                tgt_key_padding_mask=tgt_key_padding_mask,
                memory_key_padding_mask=memory_key_padding_mask
            )
        
        # Project to hidden dimension
        x = self.output_projection(x)
        
        return x