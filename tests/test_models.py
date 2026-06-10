"""
Tests for the protein data models.
"""

import pytest
import numpy as np

from protein_embeddings.models import Protein, ProteinEmbedding


class TestProtein:
    """Tests for the Protein dataclass."""
    
    def test_create_protein_minimal(self):
        """Test creating a protein with only ID."""
        protein = Protein(uniprot_id="P12345")
        assert protein.uniprot_id == "P12345"
        assert protein.sequence is None
        assert protein.go_terms == []
    
    def test_create_protein_full(self):
        """Test creating a protein with all fields."""
        protein = Protein(
            uniprot_id="P12345",
            sequence="MKTVRQERLK",
            go_terms=["GO:0008150", "GO:0003674"]
        )
        assert protein.uniprot_id == "P12345"
        assert protein.sequence == "MKTVRQERLK"
        assert len(protein.go_terms) == 2
    
    def test_protein_empty_id_raises(self):
        """Test that empty UniProt ID raises ValueError."""
        with pytest.raises(ValueError, match="UniProt ID cannot be empty"):
            Protein(uniprot_id="")
    
    def test_sequence_length(self):
        """Test sequence_length property."""
        protein = Protein(uniprot_id="P12345", sequence="MKTVRQERLK")
        assert protein.sequence_length == 10
        
        protein_no_seq = Protein(uniprot_id="P12345")
        assert protein_no_seq.sequence_length == 0
    
    def test_protein_repr(self):
        """Test string representation."""
        protein = Protein(
            uniprot_id="P12345",
            sequence="MKTVRQERLK" * 10,  # Long sequence
            go_terms=["GO:0008150", "GO:0003674", "GO:0005575"]
        )
        repr_str = repr(protein)
        assert "P12345" in repr_str
        assert "..." in repr_str  # Sequence should be truncated
        assert "3" in repr_str  # GO terms count


class TestProteinEmbedding:
    """Tests for the ProteinEmbedding dataclass."""
    
    def test_create_embedding(self):
        """Test creating an embedding container."""
        emb = ProteinEmbedding(uniprot_id="P12345")
        assert emb.uniprot_id == "P12345"
        assert emb.sequence_embedding is None
        assert emb.go_embedding is None
        assert emb.combined_embedding is None
    
    def test_combine_embeddings(self):
        """Test combining sequence and GO embeddings."""
        seq_emb = np.array([1.0, 2.0, 3.0])
        go_emb = np.array([4.0, 5.0])
        
        emb = ProteinEmbedding(
            uniprot_id="P12345",
            sequence_embedding=seq_emb,
            go_embedding=go_emb
        )
        
        combined = emb.combine_embeddings()
        
        assert combined.shape == (5,)
        assert np.allclose(combined, [1.0, 2.0, 3.0, 4.0, 5.0])
        assert emb.combined_embedding is not None
    
    def test_combine_sequence_only(self):
        """Test combining when only sequence embedding exists."""
        seq_emb = np.array([1.0, 2.0, 3.0])
        
        emb = ProteinEmbedding(
            uniprot_id="P12345",
            sequence_embedding=seq_emb
        )
        
        combined = emb.combine_embeddings()
        assert combined.shape == (3,)
    
    def test_combine_go_only(self):
        """Test combining when only GO embedding exists."""
        go_emb = np.array([4.0, 5.0])
        
        emb = ProteinEmbedding(
            uniprot_id="P12345",
            go_embedding=go_emb
        )
        
        combined = emb.combine_embeddings()
        assert combined.shape == (2,)
    
    def test_combine_no_embeddings_raises(self):
        """Test that combining with no embeddings raises error."""
        emb = ProteinEmbedding(uniprot_id="P12345")
        
        with pytest.raises(ValueError, match="No embeddings available"):
            emb.combine_embeddings()
