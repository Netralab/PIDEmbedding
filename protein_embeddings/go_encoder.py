"""
GO term encoder using multi-hot encoding and PCA dimensionality reduction.
"""

import logging
from typing import Optional
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import MultiLabelBinarizer

from .interfaces import BaseGOEncoder
from .models import Protein

logger = logging.getLogger(__name__)


class MultiHotPCAEncoder(BaseGOEncoder):
    """
    Encodes GO terms using multi-hot encoding followed by PCA dimensionality reduction.
    
    The encoder first creates a binary multi-hot vector where each position
    represents a unique GO term, then applies PCA to reduce dimensionality.
    """
    
    def __init__(
        self,
        n_components: int = 50,
        min_variance_ratio: Optional[float] = None,
    ):
        """
        Initialize the encoder.
        
        Args:
            n_components: Number of PCA components (or 'mle' for automatic selection)
            min_variance_ratio: If set, selects components to explain at least this 
                              much variance (overrides n_components)
        """
        self.n_components = n_components
        self.min_variance_ratio = min_variance_ratio
        
        self._mlb: Optional[MultiLabelBinarizer] = None
        self._pca: Optional[PCA] = None
        self._is_fitted = False
        self._go_term_vocabulary: list[str] = []
    
    @property
    def vocabulary(self) -> list[str]:
        """Return the learned GO term vocabulary."""
        return self._go_term_vocabulary
    
    @property
    def n_features_in(self) -> int:
        """Number of unique GO terms in the vocabulary."""
        return len(self._go_term_vocabulary)
    
    @property
    def n_features_out(self) -> int:
        """Number of output dimensions after PCA."""
        if self._pca is None:
            return self.n_components
        return self._pca.n_components_
    
    def fit(self, proteins: list[Protein]) -> "MultiHotPCAEncoder":
        """
        Fit the encoder on a collection of proteins.
        
        Learns the GO term vocabulary and fits the PCA model.
        
        Args:
            proteins: List of Protein objects with GO terms
            
        Returns:
            self for method chaining
        """
        logger.info(f"Fitting GO encoder on {len(proteins)} proteins")
        
        # Collect all GO terms
        all_go_terms = [p.go_terms for p in proteins]
        
        # Fit multi-label binarizer
        self._mlb = MultiLabelBinarizer()
        multi_hot = self._mlb.fit_transform(all_go_terms)
        self._go_term_vocabulary = list(self._mlb.classes_)
        
        logger.info(f"Vocabulary size: {len(self._go_term_vocabulary)} GO terms")
        logger.info(f"Multi-hot shape: {multi_hot.shape}")
        
        # Handle edge case where we have fewer samples/features than n_components
        actual_n_components = min(
            self.n_components,
            multi_hot.shape[0],
            multi_hot.shape[1]
        )
        
        if actual_n_components < self.n_components:
            logger.warning(
                f"Reducing n_components from {self.n_components} to {actual_n_components} "
                f"due to data constraints"
            )
        
        # Fit PCA
        self._pca = PCA(n_components=actual_n_components)
        self._pca.fit(multi_hot)
        
        logger.info(f"PCA components: {self._pca.n_components_}")
        logger.info(f"Explained variance ratio: {self._pca.explained_variance_ratio_.sum():.4f}")
        
        # Optionally adjust for minimum variance
        if self.min_variance_ratio is not None:
            cumsum = np.cumsum(self._pca.explained_variance_ratio_)
            n_for_variance = np.searchsorted(cumsum, self.min_variance_ratio) + 1
            if n_for_variance < self._pca.n_components_:
                logger.info(f"Reducing components to {n_for_variance} for {self.min_variance_ratio:.1%} variance")
                self._pca = PCA(n_components=n_for_variance)
                self._pca.fit(multi_hot)
        
        self._is_fitted = True
        return self
    
    def transform(self, proteins: list[Protein]) -> np.ndarray:
        """
        Transform proteins' GO terms into embeddings.
        
        Args:
            proteins: List of Protein objects
            
        Returns:
            numpy array of shape (n_proteins, n_components)
            
        Raises:
            RuntimeError: If the encoder hasn't been fitted
        """
        if not self._is_fitted:
            raise RuntimeError("Encoder must be fitted before transform")
        
        # Convert GO terms to multi-hot
        all_go_terms = [p.go_terms for p in proteins]
        multi_hot = self._mlb.transform(all_go_terms)
        
        # Apply PCA
        embeddings = self._pca.transform(multi_hot)
        
        return embeddings.astype(np.float32)
    
    def fit_transform(self, proteins: list[Protein]) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(proteins).transform(proteins)
    
    def get_feature_importance(self) -> dict[str, float]:
        """
        Get the importance of each GO term based on PCA loadings.
        
        Returns:
            Dictionary mapping GO terms to their importance scores
        """
        if not self._is_fitted:
            raise RuntimeError("Encoder must be fitted first")
        
        # Sum of squared loadings across components (weighted by explained variance)
        loadings = self._pca.components_
        weights = self._pca.explained_variance_ratio_
        
        importance = np.sum((loadings ** 2) * weights[:, np.newaxis], axis=0)
        
        return {
            go_term: float(imp)
            for go_term, imp in zip(self._go_term_vocabulary, importance)
        }


class IdentityGOEncoder(BaseGOEncoder):
    """
    Simple encoder that returns raw multi-hot encoding without PCA.
    
    Useful for testing or when PCA is not desired.
    """
    
    def __init__(self):
        self._mlb: Optional[MultiLabelBinarizer] = None
        self._is_fitted = False
    
    def fit(self, proteins: list[Protein]) -> "IdentityGOEncoder":
        """Fit the multi-label binarizer."""
        all_go_terms = [p.go_terms for p in proteins]
        self._mlb = MultiLabelBinarizer()
        self._mlb.fit(all_go_terms)
        self._is_fitted = True
        return self
    
    def transform(self, proteins: list[Protein]) -> np.ndarray:
        """Transform to multi-hot encoding."""
        if not self._is_fitted:
            raise RuntimeError("Encoder must be fitted before transform")
        
        all_go_terms = [p.go_terms for p in proteins]
        return self._mlb.transform(all_go_terms).astype(np.float32)
    
    def fit_transform(self, proteins: list[Protein]) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(proteins).transform(proteins)
