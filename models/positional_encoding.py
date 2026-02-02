import torch
import torch.nn as nn
import math
from typing import Tuple

class Learnable2DPositionalEncoding(nn.Module):
    """2D learnable positional encoding for document feature grids"""
    
    def __init__(self, 
                 embedding_dim: int = 512,
                 max_height: int = 64,
                 max_width: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        
        self.embedding_dim = embedding_dim
        self.max_height = max_height
        self.max_width = max_width
        
        # Separate embeddings for rows and columns
        self.row_embeddings = nn.Embedding(max_height, embedding_dim // 2)
        self.col_embeddings = nn.Embedding(max_width, embedding_dim // 2)
        
        # Paragraph-aware positional encoding
        self.paragraph_embedding = nn.Embedding(10, embedding_dim // 4)  # Up to 10 paragraphs
        
        # Line offset embedding (for two-line copy format)
        self.line_offset_embedding = nn.Embedding(3, embedding_dim // 4)  # 0, 1, or 2 line offset
        
        self.dropout = nn.Dropout(dropout)
        
        # Initialize embeddings
        self._init_embeddings()
    
    def _init_embeddings(self):
        """Initialize positional embeddings"""
        nn.init.normal_(self.row_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.col_embeddings.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.paragraph_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.line_offset_embedding.weight, mean=0.0, std=0.02)
    
    def create_position_grid(self, height: int, width: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Create position indices for a feature grid"""
        # Create row and column indices
        rows = torch.arange(height, device=device).unsqueeze(1).repeat(1, width)
        cols = torch.arange(width, device=device).unsqueeze(0).repeat(height, 1)
        
        # Simple paragraph detection based on row positions
        # Assuming paragraphs are separated by larger vertical gaps
        paragraph_indices = torch.zeros(height, width, device=device, dtype=torch.long)
        if height > 20:  # Only detect paragraphs if we have enough rows
            # Simple heuristic: every 1/4 of the document is a new paragraph
            para_height = height // 4
            for i in range(1, 4):
                if i * para_height < height:
                    paragraph_indices[i * para_height:, :] = i
        
        # Line offset (for two-line copy format)
        line_offset = torch.zeros(height, width, device=device, dtype=torch.long)
        # Alternate between 0 and 1 for two-line format
        for i in range(height):
            line_offset[i, :] = i % 2
        
        return rows, cols, paragraph_indices, line_offset
    
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Add 2D positional encoding to feature maps
        Args:
            features: Feature tensor of shape (B, C, H, W)
        Returns:
            Position-augmented features of shape (B, C, H, W)
        """
        b, c, h, w = features.shape
        
        # Ensure height and width are within bounds
        h = min(h, self.max_height)
        w = min(w, self.max_width)
        
        # Resize features if necessary
        if features.shape[2] != h or features.shape[3] != w:
            features = nn.functional.interpolate(
                features, size=(h, w), mode='bilinear', align_corners=False
            )
        
        # Create position grid
        device = features.device
        rows, cols, paragraph_indices, line_offset = self.create_position_grid(h, w, device)
        
        # Get embeddings
        row_emb = self.row_embeddings(rows.flatten()).view(h, w, -1)
        col_emb = self.col_embeddings(cols.flatten()).view(h, w, -1)
        para_emb = self.paragraph_embedding(paragraph_indices.flatten()).view(h, w, -1)
        line_emb = self.line_offset_embedding(line_offset.flatten()).view(h, w, -1)
        
        # Concatenate all positional embeddings
        pos_emb = torch.cat([row_emb, col_emb, para_emb, line_emb], dim=-1)
        
        # Ensure dimension matches features
        if pos_emb.shape[-1] != c:
            # Project to correct dimension using a learned projection
            # pos_emb shape: (H, W, pos_emb_dim)
            # We need to reshape it for linear projection: (H*W, pos_emb_dim) -> (H*W, c)
            h_w = pos_emb.shape[0] * pos_emb.shape[1]
            pos_emb_flat = pos_emb.view(-1, pos_emb.shape[-1])
            # Use identity for now (just pad or truncate)
            if pos_emb.shape[-1] < c:
                # Pad with zeros
                padding = torch.zeros(pos_emb.shape[0], pos_emb.shape[1], c - pos_emb.shape[-1], device=device)
                pos_emb = torch.cat([pos_emb, padding], dim=-1)
            else:
                # Truncate
                pos_emb = pos_emb[..., :c]
        
        # Add positional encoding to features
        # Reshape features to (B, H, W, C) for addition
        features = features.permute(0, 2, 3, 1)  # (B, H, W, C)
        features = features + pos_emb.unsqueeze(0)  # Add batch dimension
        features = self.dropout(features)
        features = features.permute(0, 3, 1, 2)  # Back to (B, C, H, W)
        
        return features