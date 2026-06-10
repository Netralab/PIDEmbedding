"""
Main pipeline for generating protein embeddings.

Orchestrates the fetching, encoding, and embedding generation process
using dependency injection for flexibility and testability.
"""

import logging
from typing import Optional
from pathlib import Path
import numpy as np

from .interfaces import ProteinFetcher, GOEncoder, SequenceEncoder
from .models import Protein, ProteinEmbedding

logger = logging.getLogger(__name__)


class ProteinEmbeddingPipeline:
    """
    Main pipeline for generating protein embeddings.
    
    Uses dependency injection to allow swapping out different implementations
    of fetchers, encoders, etc.
    """
    
    def __init__(
        self,
        protein_fetcher: ProteinFetcher,
        go_encoder: GOEncoder,
        sequence_encoder: SequenceEncoder,
    ):
        """
        Initialize the pipeline with injected dependencies.
        
        Args:
            protein_fetcher: Implementation for fetching protein data
            go_encoder: Implementation for encoding GO terms
            sequence_encoder: Implementation for encoding sequences
        """
        self.protein_fetcher = protein_fetcher
        self.go_encoder = go_encoder
        self.sequence_encoder = sequence_encoder
        
        self._proteins: list[Protein] = []
        self._go_embeddings: Optional[np.ndarray] = None
        self._sequence_embeddings: Optional[np.ndarray] = None
    
    @classmethod
    def from_protein_list_file(
        cls,
        filepath: str | Path,
        protein_fetcher: ProteinFetcher,
        go_encoder: GOEncoder,
        sequence_encoder: SequenceEncoder,
    ) -> "ProteinEmbeddingPipeline":
        """
        Create a pipeline and load proteins from a file.
        
        Args:
            filepath: Path to file containing UniProt IDs (one per line)
            protein_fetcher: Implementation for fetching protein data
            go_encoder: Implementation for encoding GO terms
            sequence_encoder: Implementation for encoding sequences
            
        Returns:
            Initialized pipeline with proteins loaded
        """
        pipeline = cls(protein_fetcher, go_encoder, sequence_encoder)
        pipeline.load_proteins_from_file(filepath)
        return pipeline
    
    def load_proteins_from_file(self, filepath: str | Path) -> list[str]:
        """
        Load UniProt IDs from a file.
        
        Args:
            filepath: Path to file containing UniProt IDs (one per line)
            
        Returns:
            List of loaded UniProt IDs
        """
        filepath = Path(filepath)
        
        if not filepath.exists():
            raise FileNotFoundError(f"Protein list file not found: {filepath}")
        
        with open(filepath, "r") as f:
            uniprot_ids = [
                line.strip()
                for line in f
                if line.strip() and not line.startswith("#")
            ]
        
        logger.info(f"Loaded {len(uniprot_ids)} UniProt IDs from {filepath}")
        return uniprot_ids
    
    def fetch_proteins(self, uniprot_ids: list[str]) -> list[Protein]:
        """
        Fetch protein data for the given UniProt IDs.
        
        Args:
            uniprot_ids: List of UniProt accession IDs
            
        Returns:
            List of Protein objects
        """
        logger.info(f"Fetching {len(uniprot_ids)} proteins...")
        self._proteins = self.protein_fetcher.fetch_batch(uniprot_ids)
        logger.info(f"Successfully fetched {len(self._proteins)} proteins")
        return self._proteins
    
    def generate_go_embeddings(self, proteins: Optional[list[Protein]] = None) -> np.ndarray:
        """
        Generate GO term embeddings for proteins.
        
        Args:
            proteins: Optional list of proteins (uses cached proteins if not provided)
            
        Returns:
            numpy array of GO embeddings
        """
        if proteins is None:
            proteins = self._proteins
        
        if not proteins:
            raise ValueError("No proteins available. Fetch proteins first.")
        
        logger.info("Generating GO term embeddings...")
        self._go_embeddings = self.go_encoder.fit_transform(proteins)
        logger.info(f"GO embeddings shape: {self._go_embeddings.shape}")
        return self._go_embeddings
    
    def generate_sequence_embeddings(self, proteins: Optional[list[Protein]] = None) -> np.ndarray:
        """
        Generate sequence embeddings for proteins.
        
        Args:
            proteins: Optional list of proteins (uses cached proteins if not provided)
            
        Returns:
            numpy array of sequence embeddings
        """
        if proteins is None:
            proteins = self._proteins
        
        if not proteins:
            raise ValueError("No proteins available. Fetch proteins first.")
        
        sequences = [p.sequence for p in proteins if p.sequence]
        
        if len(sequences) != len(proteins):
            logger.warning(
                f"Only {len(sequences)}/{len(proteins)} proteins have sequences"
            )
        
        logger.info("Generating sequence embeddings...")
        self._sequence_embeddings = self.sequence_encoder.encode_batch(sequences)
        logger.info(f"Sequence embeddings shape: {self._sequence_embeddings.shape}")
        return self._sequence_embeddings
    
    def generate_combined_embeddings(
        self,
        proteins: Optional[list[Protein]] = None
    ) -> list[ProteinEmbedding]:
        """
        Generate both GO and sequence embeddings and combine them.
        
        Args:
            proteins: Optional list of proteins (uses cached proteins if not provided)
            
        Returns:
            List of ProteinEmbedding objects with combined embeddings
        """
        if proteins is None:
            proteins = self._proteins
        
        go_embs = self.generate_go_embeddings(proteins)
        seq_embs = self.generate_sequence_embeddings(proteins)
        
        embeddings = []
        for i, protein in enumerate(proteins):
            emb = ProteinEmbedding(
                uniprot_id=protein.uniprot_id,
                go_embedding=go_embs[i],
                sequence_embedding=seq_embs[i],
            )
            emb.combine_embeddings()
            embeddings.append(emb)
        
        return embeddings
    
    def run(
        self,
        filepath: str | Path,
        output_path: Optional[str | Path] = None,
    ) -> list[ProteinEmbedding]:
        """
        Run the complete pipeline.
        
        Args:
            filepath: Path to file containing UniProt IDs
            output_path: Optional path to save embeddings as .npz file
            
        Returns:
            List of ProteinEmbedding objects
        """
        # Load protein IDs
        uniprot_ids = self.load_proteins_from_file(filepath)
        
        # Fetch protein data
        self.fetch_proteins(uniprot_ids)
        
        # Generate embeddings
        embeddings = self.generate_combined_embeddings()
        
        # Optionally save
        if output_path:
            self.save_embeddings(embeddings, output_path)
        
        return embeddings
    
    def save_embeddings(
        self,
        embeddings: list[ProteinEmbedding],
        output_path: str | Path,
    ):
        """
        Save embeddings to a .npz file.
        
        Args:
            embeddings: List of ProteinEmbedding objects
            output_path: Path to save the embeddings
        """
        output_path = Path(output_path)
        
        # Prepare arrays
        uniprot_ids = np.array([e.uniprot_id for e in embeddings])
        combined = np.vstack([e.combined_embedding for e in embeddings])
        go_embs = np.vstack([e.go_embedding for e in embeddings])
        seq_embs = np.vstack([e.sequence_embedding for e in embeddings])
        
        np.savez(
            output_path,
            uniprot_ids=uniprot_ids,
            combined_embeddings=combined,
            go_embeddings=go_embs,
            sequence_embeddings=seq_embs,
        )
        
        logger.info(f"Saved embeddings to {output_path}")
    
    @staticmethod
    def load_embeddings(filepath: str | Path) -> dict:
        """
        Load embeddings from a .npz file.
        
        Args:
            filepath: Path to the .npz file
            
        Returns:
            Dictionary with 'uniprot_ids', 'combined_embeddings', 
            'go_embeddings', and 'sequence_embeddings'
        """
        data = np.load(filepath)
        return {
            "uniprot_ids": data["uniprot_ids"],
            "combined_embeddings": data["combined_embeddings"],
            "go_embeddings": data["go_embeddings"],
            "sequence_embeddings": data["sequence_embeddings"],
        }
