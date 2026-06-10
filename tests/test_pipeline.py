"""
Tests for the pipeline and dependency injection container.
"""

import pytest
import tempfile
from pathlib import Path
import numpy as np

from protein_embeddings.pipeline import ProteinEmbeddingPipeline
from protein_embeddings.container import (
    Container,
    PipelineConfig,
    create_pipeline,
    create_test_pipeline,
)
from protein_embeddings.uniprot_fetcher import MockProteinFetcher
from protein_embeddings.go_encoder import MultiHotPCAEncoder
from protein_embeddings.sequence_encoder import MockSequenceEncoder
from protein_embeddings.models import Protein


class TestPipelineConfig:
    """Tests for pipeline configuration."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = PipelineConfig()
        
        assert config.use_mock_fetcher is False
        assert config.go_pca_components == 50
        assert config.sequence_batch_size == 8
    
    def test_custom_config(self):
        """Test custom configuration."""
        config = PipelineConfig(
            use_mock_fetcher=True,
            go_pca_components=100,
            sequence_device="cuda",
        )
        
        assert config.use_mock_fetcher is True
        assert config.go_pca_components == 100
        assert config.sequence_device == "cuda"


class TestContainer:
    """Tests for the dependency injection container."""
    
    def test_get_mock_components(self):
        """Test creating mock components."""
        config = PipelineConfig(
            use_mock_fetcher=True,
            use_mock_sequence_encoder=True,
        )
        container = Container(config)
        
        fetcher = container.get_protein_fetcher()
        seq_encoder = container.get_sequence_encoder()
        
        assert isinstance(fetcher, MockProteinFetcher)
        assert isinstance(seq_encoder, MockSequenceEncoder)
    
    def test_singleton_behavior(self):
        """Test that container returns same instance."""
        config = PipelineConfig(use_mock_fetcher=True)
        container = Container(config)
        
        fetcher1 = container.get_protein_fetcher()
        fetcher2 = container.get_protein_fetcher()
        
        assert fetcher1 is fetcher2
    
    def test_reset(self):
        """Test resetting the container."""
        config = PipelineConfig(use_mock_fetcher=True)
        container = Container(config)
        
        fetcher1 = container.get_protein_fetcher()
        container.reset()
        fetcher2 = container.get_protein_fetcher()
        
        assert fetcher1 is not fetcher2
    
    def test_get_pipeline(self):
        """Test getting a complete pipeline."""
        config = PipelineConfig(
            use_mock_fetcher=True,
            use_mock_sequence_encoder=True,
        )
        container = Container(config)
        
        pipeline = container.get_pipeline()
        
        assert isinstance(pipeline, ProteinEmbeddingPipeline)


class TestCreatePipeline:
    """Tests for pipeline factory functions."""
    
    def test_create_pipeline_mocks(self):
        """Test creating a pipeline with mocks."""
        pipeline = create_pipeline(use_mocks=True)
        
        assert isinstance(pipeline.protein_fetcher, MockProteinFetcher)
        assert isinstance(pipeline.sequence_encoder, MockSequenceEncoder)
    
    def test_create_test_pipeline(self):
        """Test creating a test pipeline."""
        pipeline = create_test_pipeline(seed=42)
        
        assert isinstance(pipeline.protein_fetcher, MockProteinFetcher)
        assert isinstance(pipeline.sequence_encoder, MockSequenceEncoder)


class TestProteinEmbeddingPipeline:
    """Tests for the main pipeline."""
    
    @pytest.fixture
    def mock_pipeline(self):
        """Create a pipeline with mock components."""
        return create_test_pipeline(seed=42)
    
    @pytest.fixture
    def protein_list_file(self):
        """Create a temporary protein list file."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("# Sample protein list\n")
            f.write("P12345\n")
            f.write("Q98765\n")
            f.write("A11111\n")
            return f.name
    
    def test_load_proteins_from_file(self, mock_pipeline, protein_list_file):
        """Test loading protein IDs from file."""
        ids = mock_pipeline.load_proteins_from_file(protein_list_file)
        
        assert len(ids) == 3
        assert "P12345" in ids
        assert "Q98765" in ids
        assert "A11111" in ids
    
    def test_load_proteins_file_not_found(self, mock_pipeline):
        """Test error when file not found."""
        with pytest.raises(FileNotFoundError):
            mock_pipeline.load_proteins_from_file("nonexistent.txt")
    
    def test_fetch_proteins(self, mock_pipeline):
        """Test fetching proteins."""
        proteins = mock_pipeline.fetch_proteins(["P12345", "Q98765"])
        
        assert len(proteins) == 2
        assert all(isinstance(p, Protein) for p in proteins)
        assert all(p.sequence is not None for p in proteins)
    
    def test_generate_go_embeddings(self, mock_pipeline):
        """Test generating GO embeddings."""
        mock_pipeline.fetch_proteins(["P12345", "Q98765", "A11111"])
        embeddings = mock_pipeline.generate_go_embeddings()
        
        assert embeddings.shape[0] == 3
        assert embeddings.dtype == np.float32
    
    def test_generate_sequence_embeddings(self, mock_pipeline):
        """Test generating sequence embeddings."""
        mock_pipeline.fetch_proteins(["P12345", "Q98765"])
        embeddings = mock_pipeline.generate_sequence_embeddings()
        
        assert embeddings.shape[0] == 2
        assert embeddings.dtype == np.float32
    
    def test_generate_combined_embeddings(self, mock_pipeline):
        """Test generating combined embeddings."""
        mock_pipeline.fetch_proteins(["P12345", "Q98765"])
        embeddings = mock_pipeline.generate_combined_embeddings()
        
        assert len(embeddings) == 2
        for emb in embeddings:
            assert emb.combined_embedding is not None
            assert emb.go_embedding is not None
            assert emb.sequence_embedding is not None
    
    def test_run_complete_pipeline(self, mock_pipeline, protein_list_file):
        """Test running the complete pipeline."""
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
            output_path = f.name
        
        embeddings = mock_pipeline.run(protein_list_file, output_path)
        
        assert len(embeddings) == 3
        
        # Check output file
        loaded = ProteinEmbeddingPipeline.load_embeddings(output_path)
        assert len(loaded["uniprot_ids"]) == 3
        assert loaded["combined_embeddings"].shape[0] == 3
    
    def test_save_and_load_embeddings(self, mock_pipeline):
        """Test saving and loading embeddings."""
        mock_pipeline.fetch_proteins(["P12345", "Q98765"])
        embeddings = mock_pipeline.generate_combined_embeddings()
        
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
            output_path = f.name
        
        mock_pipeline.save_embeddings(embeddings, output_path)
        
        loaded = ProteinEmbeddingPipeline.load_embeddings(output_path)
        
        assert len(loaded["uniprot_ids"]) == 2
        assert "P12345" in loaded["uniprot_ids"]
        assert loaded["combined_embeddings"].shape[0] == 2
        assert loaded["go_embeddings"].shape[0] == 2
        assert loaded["sequence_embeddings"].shape[0] == 2
    
    def test_generate_embeddings_no_proteins_raises(self, mock_pipeline):
        """Test that generating embeddings without proteins raises error."""
        with pytest.raises(ValueError, match="No proteins available"):
            mock_pipeline.generate_go_embeddings()
    
    def test_from_protein_list_file(self, protein_list_file):
        """Test factory method from protein list file."""
        fetcher = MockProteinFetcher(seed=42)
        go_encoder = MultiHotPCAEncoder(n_components=10)
        seq_encoder = MockSequenceEncoder()
        
        pipeline = ProteinEmbeddingPipeline.from_protein_list_file(
            protein_list_file,
            protein_fetcher=fetcher,
            go_encoder=go_encoder,
            sequence_encoder=seq_encoder,
        )
        
        assert isinstance(pipeline, ProteinEmbeddingPipeline)


class TestPipelineIntegration:
    """Integration tests for the complete pipeline."""
    
    @pytest.mark.integration
    def test_end_to_end_with_mocks(self):
        """Test complete end-to-end flow with mocks."""
        # Create protein list
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("P00001\n")
            f.write("P00002\n")
            f.write("P00003\n")
            f.write("P00004\n")
            f.write("P00005\n")
            protein_file = f.name
        
        with tempfile.NamedTemporaryFile(suffix='.npz', delete=False) as f:
            output_file = f.name
        
        # Create and run pipeline
        pipeline = create_test_pipeline(seed=42)
        embeddings = pipeline.run(protein_file, output_file)
        
        # Verify results
        assert len(embeddings) == 5
        
        # Verify saved file
        loaded = ProteinEmbeddingPipeline.load_embeddings(output_file)
        assert loaded["combined_embeddings"].shape[0] == 5
        
        # Verify embedding dimensions
        go_dim = loaded["go_embeddings"].shape[1]
        seq_dim = loaded["sequence_embeddings"].shape[1]
        combined_dim = loaded["combined_embeddings"].shape[1]
        
        assert combined_dim == go_dim + seq_dim
