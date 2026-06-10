"""
UniProt API client for fetching protein data.
"""

import re
import time
import logging
from typing import Optional
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .interfaces import BaseProteinFetcher
from .models import Protein

logger = logging.getLogger(__name__)


class UniProtFetcher(BaseProteinFetcher):
    """
    Fetches protein sequences and GO terms from the UniProt API.
    
    Implements rate limiting and retry logic for robustness.
    """
    
    BASE_URL = "https://rest.uniprot.org/uniprotkb"
    
    def __init__(
        self,
        timeout: int = 30,
        max_retries: int = 3,
        delay_between_requests: float = 0.1,
    ):
        """
        Initialize the UniProt fetcher.
        
        Args:
            timeout: Request timeout in seconds
            max_retries: Maximum number of retry attempts
            delay_between_requests: Delay between requests to avoid rate limiting
        """
        self.timeout = timeout
        self.max_retries = max_retries
        self.delay_between_requests = delay_between_requests
        self._session = self._create_session()
    
    def _create_session(self) -> requests.Session:
        """Create a requests session with retry logic."""
        session = requests.Session()
        retry_strategy = Retry(
            total=self.max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        return session
    
    def fetch(self, uniprot_id: str) -> Protein:
        """
        Fetch a single protein by UniProt ID.
        
        Args:
            uniprot_id: The UniProt accession ID
            
        Returns:
            Protein object with sequence and GO terms
            
        Raises:
            ValueError: If the protein cannot be found
            requests.RequestException: If the API request fails
        """
        url = f"{self.BASE_URL}/{uniprot_id}"
        headers = {"Accept": "application/json"}
        
        logger.info(f"Fetching protein: {uniprot_id}")
        
        response = self._session.get(url, headers=headers, timeout=self.timeout)
        
        if response.status_code == 404:
            raise ValueError(f"Protein not found: {uniprot_id}")
        
        response.raise_for_status()
        data = response.json()
        
        return self._parse_protein_data(uniprot_id, data)
    
    def fetch_batch(self, uniprot_ids: list[str]) -> list[Protein]:
        """
        Fetch multiple proteins by their UniProt IDs.
        
        Args:
            uniprot_ids: List of UniProt accession IDs
            
        Returns:
            List of Protein objects
        """
        proteins = []
        failed = []
        
        for i, uniprot_id in enumerate(uniprot_ids):
            try:
                protein = self.fetch(uniprot_id)
                proteins.append(protein)
                logger.info(f"Fetched {i+1}/{len(uniprot_ids)}: {uniprot_id}")
            except Exception as e:
                logger.warning(f"Failed to fetch {uniprot_id}: {e}")
                failed.append(uniprot_id)
            
            # Rate limiting
            if i < len(uniprot_ids) - 1:
                time.sleep(self.delay_between_requests)
        
        if failed:
            logger.warning(f"Failed to fetch {len(failed)} proteins: {failed}")
        
        return proteins
    
    def _parse_protein_data(self, uniprot_id: str, data: dict) -> Protein:
        """Parse the UniProt API response into a Protein object."""
        # Extract sequence
        sequence = data.get("sequence", {}).get("value", "")
        
        # Extract GO terms
        go_terms = []
        for xref in data.get("uniProtKBCrossReferences", []):
            if xref.get("database") == "GO":
                go_id = xref.get("id")
                if go_id:
                    go_terms.append(go_id)
        
        return Protein(
            uniprot_id=uniprot_id,
            sequence=sequence,
            go_terms=go_terms
        )


class MockProteinFetcher(BaseProteinFetcher):
    """
    Mock protein fetcher for testing purposes.
    
    Generates synthetic protein data without API calls.
    """
    
    AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
    
    def __init__(self, seed: Optional[int] = None):
        """
        Initialize the mock fetcher.
        
        Args:
            seed: Random seed for reproducibility
        """
        import random
        self._random = random.Random(seed)
    
    def fetch(self, uniprot_id: str) -> Protein:
        """Generate a mock protein."""
        # Generate random sequence (100-500 amino acids)
        seq_length = self._random.randint(100, 500)
        sequence = "".join(
            self._random.choice(self.AMINO_ACIDS) for _ in range(seq_length)
        )
        
        # Generate random GO terms (5-15 terms)
        num_go_terms = self._random.randint(5, 15)
        go_terms = [
            f"GO:{self._random.randint(1, 99999):07d}"
            for _ in range(num_go_terms)
        ]
        
        return Protein(
            uniprot_id=uniprot_id,
            sequence=sequence,
            go_terms=go_terms
        )
    
    def fetch_batch(self, uniprot_ids: list[str]) -> list[Protein]:
        """Generate mock proteins for all IDs."""
        return [self.fetch(uid) for uid in uniprot_ids]
