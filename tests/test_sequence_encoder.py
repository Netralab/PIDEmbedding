"""
Tests for the sequence encoder.
"""

import pytest
import numpy as np

from protein_embeddings.sequence_encoder import ProtBertEncoder, MockSequenceEncoder


class TestProtBertEncoder:
    """Tests for the ProtBERT encoder preprocessing."""
    
    def test_preprocess_sequence_basic(self):
        """Test basic sequence preprocessing."""
        sequence = "MKTVRQERLK"
        processed = ProtBertEncoder.preprocess_sequence(sequence)
        
        assert processed == "M K T V R Q E R L K"
    
    def test_preprocess_lowercase(self):
        """Test that lowercase is converted."""
        sequence = "mktvrqerlk"
        processed = ProtBertEncoder.preprocess_sequence(sequence)
        
        assert processed == "M K T V R Q E R L K"
    
    def test_preprocess_rare_amino_acids(self):
        """Test replacement of rare amino acids."""
        # U, Z, O, B should be replaced with X
        sequence = "MKUTZOB"
        processed = ProtBertEncoder.preprocess_sequence(sequence)
        
        assert processed == "M K X T X X X"
    
    def test_preprocess_mixed_case(self):
        """Test mixed case input."""
        sequence = "MkTvRq"
        processed = ProtBertEncoder.preprocess_sequence(sequence)
        
        assert processed == "M K T V R Q"


class TestMockSequenceEncoder:
    """Tests for the mock sequence encoder."""
    
    def test_encode_single(self):
        """Test encoding a single sequence."""
        encoder = MockSequenceEncoder(embedding_dim=64)
        embedding = encoder.encode("MKTVRQERLK")
        
        assert embedding.shape == (64,)
        assert embedding.dtype == np.float32
    
    def test_encode_batch(self):
        """Test encoding multiple sequences."""
        encoder = MockSequenceEncoder(embedding_dim=64)
        embeddings = encoder.encode_batch(["MKTVRQ", "ERLKSI", "QWERTY"])
        
        assert embeddings.shape == (3, 64)
        assert embeddings.dtype == np.float32
    
    def test_deterministic_encoding(self):
        """Test that same sequence produces same embedding."""
        encoder = MockSequenceEncoder(embedding_dim=64)
        
        emb1 = encoder.encode("MKTVRQERLK")
        emb2 = encoder.encode("MKTVRQERLK")
        
        assert np.allclose(emb1, emb2)
    
    def test_different_sequences(self):
        """Test that different sequences produce different embeddings."""
        encoder = MockSequenceEncoder(embedding_dim=64)
        
        emb1 = encoder.encode("MKTVRQERLK")
        emb2 = encoder.encode("QQQQQQQQQ")
        
        assert not np.allclose(emb1, emb2)
    
    def test_embedding_dim_configurable(self):
        """Test that embedding dimension is configurable."""
        encoder_small = MockSequenceEncoder(embedding_dim=32)
        encoder_large = MockSequenceEncoder(embedding_dim=1024)
        
        assert encoder_small.encode("MKTV").shape == (32,)
        assert encoder_large.encode("MKTV").shape == (1024,)


class TestProtBertEncoderIntegration:
    """Integration tests for ProtBERT (requires model download)."""
    
    @pytest.fixture
    def encoder(self):
        """Create encoder but don't initialize yet."""
        return ProtBertEncoder(device="cpu", batch_size=2)
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_encode_single_sequence(self, encoder):
        """Test encoding a single sequence with real model."""
        embedding = encoder.encode("MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG")
        
        assert embedding.shape == (1024,)
        assert embedding.dtype == np.float32
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_encode_batch(self, encoder):
        """Test encoding multiple sequences."""
        sequences = [
            "MKTVRQERLK",
            "SIVRILERSKEPVSGAQLAEELSVSRQVIVQ",
            "DIAYLRSLGYNIVATPRGYVLAGG",
        ]
        
        embeddings = encoder.encode_batch(sequences)
        
        assert embeddings.shape == (3, 1024)
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_embedding_dim_property(self, encoder):
        """Test embedding dimension property."""
        assert encoder.embedding_dim == 1024
    
    @pytest.mark.slow
    @pytest.mark.integration
    def test_different_pooling_strategies(self):
        """Test different pooling strategies produce different results."""
        sequence = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQ"
        
        encoder_mean = ProtBertEncoder(device="cpu", pooling="mean")
        encoder_cls = ProtBertEncoder(device="cpu", pooling="cls")
        encoder_max = ProtBertEncoder(device="cpu", pooling="max")
        
        emb_mean = encoder_mean.encode(sequence)
        emb_cls = encoder_cls.encode(sequence)
        emb_max = encoder_max.encode(sequence)
        
        # Different strategies should give different results
        assert not np.allclose(emb_mean, emb_cls)
        assert not np.allclose(emb_mean, emb_max)
