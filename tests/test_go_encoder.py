"""
Tests for the GO term encoder.
"""

import pytest
import numpy as np

from protein_embeddings.go_encoder import MultiHotPCAEncoder, IdentityGOEncoder
from protein_embeddings.models import Protein


class TestMultiHotPCAEncoder:
    """Tests for the multi-hot + PCA GO encoder."""
    
    @pytest.fixture
    def sample_proteins(self):
        """Create sample proteins with GO terms."""
        return [
            Protein(uniprot_id="P1", go_terms=["GO:0001", "GO:0002", "GO:0003"]),
            Protein(uniprot_id="P2", go_terms=["GO:0001", "GO:0004"]),
            Protein(uniprot_id="P3", go_terms=["GO:0002", "GO:0003", "GO:0005"]),
            Protein(uniprot_id="P4", go_terms=["GO:0001", "GO:0002", "GO:0003", "GO:0004", "GO:0005"]),
            Protein(uniprot_id="P5", go_terms=["GO:0003", "GO:0005"]),
        ]
    
    def test_fit(self, sample_proteins):
        """Test fitting the encoder."""
        encoder = MultiHotPCAEncoder(n_components=3)
        encoder.fit(sample_proteins)
        
        assert encoder._is_fitted
        assert len(encoder.vocabulary) == 5  # 5 unique GO terms
        assert encoder.n_features_in == 5
    
    def test_transform(self, sample_proteins):
        """Test transforming proteins."""
        encoder = MultiHotPCAEncoder(n_components=3)
        encoder.fit(sample_proteins)
        
        embeddings = encoder.transform(sample_proteins)
        
        assert embeddings.shape == (5, 3)
        assert embeddings.dtype == np.float32
    
    def test_fit_transform(self, sample_proteins):
        """Test fit_transform."""
        encoder = MultiHotPCAEncoder(n_components=3)
        embeddings = encoder.fit_transform(sample_proteins)
        
        assert embeddings.shape == (5, 3)
        assert encoder._is_fitted
    
    def test_transform_before_fit_raises(self, sample_proteins):
        """Test that transform before fit raises error."""
        encoder = MultiHotPCAEncoder(n_components=3)
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            encoder.transform(sample_proteins)
    
    def test_n_components_adjustment(self):
        """Test that n_components is adjusted when data is small."""
        # Only 2 proteins and 3 GO terms
        proteins = [
            Protein(uniprot_id="P1", go_terms=["GO:0001", "GO:0002"]),
            Protein(uniprot_id="P2", go_terms=["GO:0002", "GO:0003"]),
        ]
        
        encoder = MultiHotPCAEncoder(n_components=50)  # Larger than data
        encoder.fit(proteins)
        
        # Should be adjusted down
        assert encoder.n_features_out <= min(2, 3)
    
    def test_transform_new_proteins(self, sample_proteins):
        """Test transforming proteins not seen during fit."""
        encoder = MultiHotPCAEncoder(n_components=3)
        encoder.fit(sample_proteins)
        
        # New protein with some known and some unknown GO terms
        new_proteins = [
            Protein(uniprot_id="P6", go_terms=["GO:0001", "GO:0099"]),  # GO:0099 is new
        ]
        
        embeddings = encoder.transform(new_proteins)
        assert embeddings.shape == (1, 3)
    
    def test_empty_go_terms(self, sample_proteins):
        """Test handling proteins with empty GO terms."""
        encoder = MultiHotPCAEncoder(n_components=3)
        encoder.fit(sample_proteins)
        
        empty_protein = [Protein(uniprot_id="P7", go_terms=[])]
        embeddings = encoder.transform(empty_protein)
        
        assert embeddings.shape == (1, 3)
    
    def test_get_feature_importance(self, sample_proteins):
        """Test getting feature importance."""
        encoder = MultiHotPCAEncoder(n_components=3)
        encoder.fit(sample_proteins)
        
        importance = encoder.get_feature_importance()
        
        assert len(importance) == 5
        assert all(isinstance(v, float) for v in importance.values())
        assert all(v >= 0 for v in importance.values())
    
    def test_get_feature_importance_before_fit_raises(self):
        """Test that getting importance before fit raises error."""
        encoder = MultiHotPCAEncoder(n_components=3)
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            encoder.get_feature_importance()
    
    def test_min_variance_ratio(self, sample_proteins):
        """Test minimum variance ratio parameter."""
        encoder = MultiHotPCAEncoder(
            n_components=5,
            min_variance_ratio=0.95
        )
        encoder.fit(sample_proteins)
        
        # With min_variance, might use fewer components
        assert encoder._pca.explained_variance_ratio_.sum() >= 0.95 or \
               encoder.n_features_out == min(5, len(sample_proteins))


class TestIdentityGOEncoder:
    """Tests for the identity (no PCA) GO encoder."""
    
    @pytest.fixture
    def sample_proteins(self):
        """Create sample proteins with GO terms."""
        return [
            Protein(uniprot_id="P1", go_terms=["GO:0001", "GO:0002"]),
            Protein(uniprot_id="P2", go_terms=["GO:0002", "GO:0003"]),
        ]
    
    def test_fit_transform(self, sample_proteins):
        """Test fit_transform returns multi-hot encoding."""
        encoder = IdentityGOEncoder()
        embeddings = encoder.fit_transform(sample_proteins)
        
        # Should be (n_proteins, n_unique_go_terms)
        assert embeddings.shape == (2, 3)
        assert embeddings.dtype == np.float32
    
    def test_multi_hot_values(self, sample_proteins):
        """Test that multi-hot encoding has correct values."""
        encoder = IdentityGOEncoder()
        embeddings = encoder.fit_transform(sample_proteins)
        
        # All values should be 0 or 1
        assert np.all((embeddings == 0) | (embeddings == 1))
        
        # Each protein should have correct number of 1s
        assert embeddings[0].sum() == 2  # P1 has 2 GO terms
        assert embeddings[1].sum() == 2  # P2 has 2 GO terms
    
    def test_transform_before_fit_raises(self, sample_proteins):
        """Test that transform before fit raises error."""
        encoder = IdentityGOEncoder()
        
        with pytest.raises(RuntimeError, match="must be fitted"):
            encoder.transform(sample_proteins)
