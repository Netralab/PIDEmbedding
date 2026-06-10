"""
Data models for the protein embeddings pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional
import numpy as np


@dataclass
class Protein:
    """Represents a protein with its associated data."""
    
    uniprot_id: str
    sequence: Optional[str] = None
    go_terms: list[str] = field(default_factory=list)
    
    def __post_init__(self):
        """Validate protein data after initialization."""
        if not self.uniprot_id:
            raise ValueError("UniProt ID cannot be empty")
    
    @property
    def sequence_length(self) -> int:
        """Return the length of the amino acid sequence."""
        return len(self.sequence) if self.sequence else 0
    
    def __repr__(self) -> str:
        seq_preview = (self.sequence[:20] + "...") if self.sequence and len(self.sequence) > 20 else self.sequence
        return f"Protein(id={self.uniprot_id}, seq={seq_preview}, go_terms={len(self.go_terms)})"


@dataclass
class ProteinEmbedding:
    """Container for protein embeddings."""
    
    uniprot_id: str
    sequence_embedding: Optional[np.ndarray] = None
    go_embedding: Optional[np.ndarray] = None
    combined_embedding: Optional[np.ndarray] = None
    
    def combine_embeddings(self) -> np.ndarray:
        """Concatenate sequence and GO embeddings into a single vector."""
        embeddings = []
        if self.sequence_embedding is not None:
            embeddings.append(self.sequence_embedding.flatten())
        if self.go_embedding is not None:
            embeddings.append(self.go_embedding.flatten())
        
        if not embeddings:
            raise ValueError("No embeddings available to combine")
        
        self.combined_embedding = np.concatenate(embeddings)
        return self.combined_embedding
