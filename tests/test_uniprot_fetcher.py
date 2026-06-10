"""
Tests for the UniProt protein fetcher.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
import requests

from protein_embeddings.uniprot_fetcher import UniProtFetcher, MockProteinFetcher
from protein_embeddings.models import Protein


class TestMockProteinFetcher:
    """Tests for the mock protein fetcher."""
    
    def test_fetch_single(self):
        """Test fetching a single protein."""
        fetcher = MockProteinFetcher(seed=42)
        protein = fetcher.fetch("P12345")
        
        assert protein.uniprot_id == "P12345"
        assert protein.sequence is not None
        assert len(protein.sequence) >= 100
        assert len(protein.go_terms) >= 5
    
    def test_fetch_batch(self):
        """Test fetching multiple proteins."""
        fetcher = MockProteinFetcher(seed=42)
        proteins = fetcher.fetch_batch(["P12345", "Q98765", "A11111"])
        
        assert len(proteins) == 3
        for protein in proteins:
            assert protein.sequence is not None
            assert len(protein.go_terms) > 0
    
    def test_reproducibility(self):
        """Test that same seed produces same results."""
        fetcher1 = MockProteinFetcher(seed=42)
        fetcher2 = MockProteinFetcher(seed=42)
        
        protein1 = fetcher1.fetch("P12345")
        protein2 = fetcher2.fetch("P12345")
        
        assert protein1.sequence == protein2.sequence
        assert protein1.go_terms == protein2.go_terms
    
    def test_different_seeds(self):
        """Test that different seeds produce different results."""
        fetcher1 = MockProteinFetcher(seed=42)
        fetcher2 = MockProteinFetcher(seed=123)
        
        protein1 = fetcher1.fetch("P12345")
        protein2 = fetcher2.fetch("P12345")
        
        assert protein1.sequence != protein2.sequence
    
    def test_go_term_format(self):
        """Test GO terms are in correct format."""
        fetcher = MockProteinFetcher(seed=42)
        protein = fetcher.fetch("P12345")
        
        for go_term in protein.go_terms:
            assert go_term.startswith("GO:")
            assert len(go_term) == 10  # GO:0000000 format


class TestUniProtFetcher:
    """Tests for the real UniProt fetcher (with mocked API)."""
    
    @pytest.fixture
    def mock_response_data(self):
        """Sample UniProt API response."""
        return {
            "primaryAccession": "P12345",
            "sequence": {
                "value": "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"
            },
            "uniProtKBCrossReferences": [
                {"database": "GO", "id": "GO:0008150"},
                {"database": "GO", "id": "GO:0003674"},
                {"database": "GO", "id": "GO:0005575"},
                {"database": "PDB", "id": "1ABC"},  # Should be ignored
            ]
        }
    
    def test_fetch_success(self, mock_response_data):
        """Test successful protein fetch."""
        fetcher = UniProtFetcher()
        
        with patch.object(fetcher._session, 'get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 200
            mock_response.json.return_value = mock_response_data
            mock_get.return_value = mock_response
            
            protein = fetcher.fetch("P12345")
            
            assert protein.uniprot_id == "P12345"
            assert "MKTVRQERLK" in protein.sequence
            assert len(protein.go_terms) == 3
            assert "GO:0008150" in protein.go_terms
    
    def test_fetch_not_found(self):
        """Test handling of non-existent protein."""
        fetcher = UniProtFetcher()
        
        with patch.object(fetcher._session, 'get') as mock_get:
            mock_response = Mock()
            mock_response.status_code = 404
            mock_get.return_value = mock_response
            
            with pytest.raises(ValueError, match="Protein not found"):
                fetcher.fetch("INVALID_ID")
    
    def test_fetch_batch_partial_failure(self, mock_response_data):
        """Test batch fetch with some failures."""
        fetcher = UniProtFetcher(delay_between_requests=0)
        
        call_count = [0]
        
        def mock_get_side_effect(*args, **kwargs):
            call_count[0] += 1
            mock_response = Mock()
            if "INVALID" in args[0]:
                mock_response.status_code = 404
            else:
                mock_response.status_code = 200
                mock_response.json.return_value = mock_response_data
            return mock_response
        
        with patch.object(fetcher._session, 'get', side_effect=mock_get_side_effect):
            proteins = fetcher.fetch_batch(["P12345", "INVALID", "Q98765"])
            
            assert len(proteins) == 2  # One failed
    
    def test_parse_protein_data(self, mock_response_data):
        """Test parsing of UniProt response data."""
        fetcher = UniProtFetcher()
        protein = fetcher._parse_protein_data("P12345", mock_response_data)
        
        assert protein.uniprot_id == "P12345"
        assert protein.sequence == mock_response_data["sequence"]["value"]
        assert len(protein.go_terms) == 3
    
    def test_parse_protein_no_go_terms(self):
        """Test parsing protein with no GO terms."""
        fetcher = UniProtFetcher()
        data = {
            "sequence": {"value": "MKTVRQERLK"},
            "uniProtKBCrossReferences": []
        }
        
        protein = fetcher._parse_protein_data("P12345", data)
        assert protein.go_terms == []
    
    def test_session_retry_configuration(self):
        """Test that session has retry configuration."""
        fetcher = UniProtFetcher(max_retries=5)
        
        # Check that adapter is mounted
        adapters = list(fetcher._session.adapters.values())
        assert len(adapters) > 0
