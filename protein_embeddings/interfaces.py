"""
Abstract interfaces for the protein embeddings pipeline.

These define the contracts that implementations must follow,
enabling dependency injection and easy testing/mocking.
"""

from abc import ABC, abstractmethod
from typing import Protocol, runtime_checkable
import numpy as np

from .models import Protein, ProteinEmbedding


@runtime_checkable
class ProteinFetcher(Protocol):
    """Interface for fetching protein data from a database."""
    
    def fetch(self, uniprot_id: str) -> Protein:
        """Fetch a single protein by UniProt ID."""
        ...
    
    def fetch_batch(self, uniprot_ids: list[str]) -> list[Protein]:
        """Fetch multiple proteins by their UniProt IDs."""
        ...


@runtime_checkable
class GOEncoder(Protocol):
    """Interface for encoding GO terms into vector representations."""
    
    def fit(self, proteins: list[Protein]) -> "GOEncoder":
        """Fit the encoder on a collection of proteins."""
        ...
    
    def transform(self, proteins: list[Protein]) -> np.ndarray:
        """Transform proteins' GO terms into embeddings."""
        ...
    
    def fit_transform(self, proteins: list[Protein]) -> np.ndarray:
        """Fit and transform in one step."""
        ...


@runtime_checkable
class SequenceEncoder(Protocol):
    """Interface for encoding amino acid sequences into vector representations."""
    
    def encode(self, sequence: str) -> np.ndarray:
        """Encode a single amino acid sequence."""
        ...
    
    def encode_batch(self, sequences: list[str]) -> np.ndarray:
        """Encode multiple sequences."""
        ...


class BaseProteinFetcher(ABC):
    """Abstract base class for protein fetchers."""
    
    @abstractmethod
    def fetch(self, uniprot_id: str) -> Protein:
        """Fetch a single protein by UniProt ID."""
        pass
    
    @abstractmethod
    def fetch_batch(self, uniprot_ids: list[str]) -> list[Protein]:
        """Fetch multiple proteins by their UniProt IDs."""
        pass


class BaseGOEncoder(ABC):
    """Abstract base class for GO term encoders."""
    
    @abstractmethod
    def fit(self, proteins: list[Protein]) -> "BaseGOEncoder":
        """Fit the encoder on a collection of proteins."""
        pass
    
    @abstractmethod
    def transform(self, proteins: list[Protein]) -> np.ndarray:
        """Transform proteins' GO terms into embeddings."""
        pass
    
    def fit_transform(self, proteins: list[Protein]) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(proteins).transform(proteins)


class BaseSequenceEncoder(ABC):
    """Abstract base class for sequence encoders."""
    
    @abstractmethod
    def encode(self, sequence: str) -> np.ndarray:
        """Encode a single amino acid sequence."""
        pass
    
    @abstractmethod
    def encode_batch(self, sequences: list[str]) -> np.ndarray:
        """Encode multiple sequences."""
        pass
