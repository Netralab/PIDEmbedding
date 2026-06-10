"""
ProtBERT-based sequence encoder for generating protein embeddings.
"""

import re
import logging
from typing import Optional
import numpy as np

from .interfaces import BaseSequenceEncoder

logger = logging.getLogger(__name__)


class ProtBertEncoder(BaseSequenceEncoder):
    """
    Encodes protein sequences using the ProtBERT model from HuggingFace.
    
    Uses the Rostlab/prot_bert model to generate embeddings by taking
    the mean of the last hidden states (excluding special tokens).
    """
    
    MODEL_NAME = "Rostlab/prot_bert"
    
    def __init__(
        self,
        device: Optional[str] = None,
        batch_size: int = 8,
        max_length: int = 1024,
        pooling: str = "mean",
    ):
        """
        Initialize the ProtBERT encoder.
        
        Args:
            device: Device to run the model on ('cuda', 'cpu', or None for auto)
            batch_size: Batch size for encoding multiple sequences
            max_length: Maximum sequence length (sequences longer will be truncated)
            pooling: Pooling strategy ('mean', 'cls', or 'max')
        """
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.pooling = pooling
        
        self._model = None
        self._tokenizer = None
        self._initialized = False
    
    def _initialize(self):
        """Lazy initialization of the model and tokenizer."""
        if self._initialized:
            return
        
        logger.info(f"Loading ProtBERT model: {self.MODEL_NAME}")
        
        import torch
        from transformers import BertModel, BertTokenizer
        
        # Determine device
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer and model
        self._tokenizer = BertTokenizer.from_pretrained(
            self.MODEL_NAME,
            do_lower_case=False
        )
        self._model = BertModel.from_pretrained(self.MODEL_NAME)
        self._model.to(self.device)
        self._model.eval()
        
        self._initialized = True
        logger.info("ProtBERT model loaded successfully")
    
    @staticmethod
    def preprocess_sequence(sequence: str) -> str:
        """
        Preprocess a protein sequence for ProtBERT.
        
        - Converts to uppercase
        - Adds spaces between amino acids
        - Replaces rare amino acids (U, Z, O, B) with X
        
        Args:
            sequence: Raw amino acid sequence
            
        Returns:
            Preprocessed sequence ready for tokenization
        """
        # Uppercase
        sequence = sequence.upper()
        
        # Replace rare amino acids
        sequence = re.sub(r"[UZOB]", "X", sequence)
        
        # Add spaces between amino acids
        sequence = " ".join(list(sequence))
        
        return sequence
    
    def encode(self, sequence: str) -> np.ndarray:
        """
        Encode a single amino acid sequence.
        
        Args:
            sequence: Amino acid sequence (e.g., "MKTVRQERLK...")
            
        Returns:
            numpy array of shape (hidden_size,) - typically (1024,) for ProtBERT
        """
        return self.encode_batch([sequence])[0]
    
    def encode_batch(self, sequences: list[str]) -> np.ndarray:
        """
        Encode multiple sequences.
        
        Args:
            sequences: List of amino acid sequences
            
        Returns:
            numpy array of shape (n_sequences, hidden_size)
        """
        self._initialize()
        
        import torch
        
        all_embeddings = []
        
        # Process in batches
        for i in range(0, len(sequences), self.batch_size):
            batch = sequences[i:i + self.batch_size]
            
            # Preprocess sequences
            preprocessed = [self.preprocess_sequence(seq) for seq in batch]
            
            # Tokenize
            encoded = self._tokenizer(
                preprocessed,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            
            # Move to device
            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            
            # Get embeddings
            with torch.no_grad():
                outputs = self._model(**encoded)
                hidden_states = outputs.last_hidden_state
            
            # Pool embeddings based on strategy
            batch_embeddings = self._pool_embeddings(
                hidden_states,
                encoded["attention_mask"]
            )
            
            all_embeddings.append(batch_embeddings.cpu().numpy())
            
            logger.debug(f"Encoded batch {i // self.batch_size + 1}")
        
        return np.vstack(all_embeddings).astype(np.float32)
    
    def _pool_embeddings(self, hidden_states, attention_mask):
        """
        Pool hidden states into a single vector per sequence.
        
        Args:
            hidden_states: Tensor of shape (batch, seq_len, hidden_size)
            attention_mask: Tensor of shape (batch, seq_len)
            
        Returns:
            Tensor of shape (batch, hidden_size)
        """
        import torch
        
        if self.pooling == "cls":
            # Use [CLS] token embedding
            return hidden_states[:, 0, :]
        
        elif self.pooling == "max":
            # Max pooling over sequence (ignoring padding)
            hidden_states = hidden_states.masked_fill(
                ~attention_mask.unsqueeze(-1).bool(),
                float("-inf")
            )
            return hidden_states.max(dim=1).values
        
        else:  # mean pooling (default)
            # Mean pooling over sequence (ignoring special tokens and padding)
            # Exclude [CLS] (position 0) and [SEP] (last position)
            mask = attention_mask.unsqueeze(-1).float()
            # Zero out special tokens
            mask[:, 0] = 0  # [CLS]
            # Find [SEP] positions and zero them out
            for i in range(mask.size(0)):
                seq_len = attention_mask[i].sum().item()
                if seq_len > 1:
                    mask[i, int(seq_len) - 1] = 0  # [SEP]
            
            # Compute mean
            summed = (hidden_states * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1)  # Avoid division by zero
            return summed / counts
    
    @property
    def embedding_dim(self) -> int:
        """Return the embedding dimension (1024 for ProtBERT)."""
        return 1024


class MockSequenceEncoder(BaseSequenceEncoder):
    """
    Mock sequence encoder for testing purposes.
    
    Generates deterministic random embeddings based on sequence content.
    """
    
    def __init__(self, embedding_dim: int = 1024, seed: Optional[int] = None):
        """
        Initialize the mock encoder.
        
        Args:
            embedding_dim: Dimension of output embeddings
            seed: Random seed for reproducibility
        """
        self.embedding_dim = embedding_dim
        self.seed = seed
    
    def encode(self, sequence: str) -> np.ndarray:
        """Generate a mock embedding based on sequence hash."""
        # Use sequence hash as seed for reproducibility
        import hashlib
        seq_hash = int(hashlib.md5(sequence.encode()).hexdigest(), 16)
        rng = np.random.RandomState(seq_hash % (2**31))
        return rng.randn(self.embedding_dim).astype(np.float32)
    
    def encode_batch(self, sequences: list[str]) -> np.ndarray:
        """Generate mock embeddings for all sequences."""
        return np.vstack([self.encode(seq) for seq in sequences])
