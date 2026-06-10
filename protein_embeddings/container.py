"""
Dependency injection container for configuring the protein embeddings pipeline.

Provides factory methods for creating pre-configured pipeline instances
with different component implementations.
"""

from dataclasses import dataclass
from typing import Optional

from .interfaces import ProteinFetcher, GOEncoder, SequenceEncoder
from .uniprot_fetcher import UniProtFetcher, MockProteinFetcher
from .go_encoder import MultiHotPCAEncoder, IdentityGOEncoder
from .sequence_encoder import ProtBertEncoder, MockSequenceEncoder
from .pipeline import ProteinEmbeddingPipeline


@dataclass
class PipelineConfig:
    """Configuration for the protein embeddings pipeline."""
    
    # Fetcher settings
    use_mock_fetcher: bool = False
    fetcher_timeout: int = 30
    fetcher_max_retries: int = 3
    fetcher_delay: float = 0.1
    
    # GO encoder settings
    go_pca_components: int = 50
    go_min_variance: Optional[float] = None
    use_identity_go_encoder: bool = False
    
    # Sequence encoder settings
    use_mock_sequence_encoder: bool = False
    sequence_device: Optional[str] = None
    sequence_batch_size: int = 8
    sequence_max_length: int = 1024
    sequence_pooling: str = "mean"
    
    # General settings
    random_seed: Optional[int] = None


class Container:
    """
    Dependency injection container.
    
    Creates and configures all pipeline components based on configuration.
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the container with configuration.
        
        Args:
            config: Pipeline configuration (uses defaults if not provided)
        """
        self.config = config or PipelineConfig()
        self._instances: dict = {}
    
    def get_protein_fetcher(self) -> ProteinFetcher:
        """Get or create the protein fetcher instance."""
        if "protein_fetcher" not in self._instances:
            if self.config.use_mock_fetcher:
                self._instances["protein_fetcher"] = MockProteinFetcher(
                    seed=self.config.random_seed
                )
            else:
                self._instances["protein_fetcher"] = UniProtFetcher(
                    timeout=self.config.fetcher_timeout,
                    max_retries=self.config.fetcher_max_retries,
                    delay_between_requests=self.config.fetcher_delay,
                )
        return self._instances["protein_fetcher"]
    
    def get_go_encoder(self) -> GOEncoder:
        """Get or create the GO encoder instance."""
        if "go_encoder" not in self._instances:
            if self.config.use_identity_go_encoder:
                self._instances["go_encoder"] = IdentityGOEncoder()
            else:
                self._instances["go_encoder"] = MultiHotPCAEncoder(
                    n_components=self.config.go_pca_components,
                    min_variance_ratio=self.config.go_min_variance,
                )
        return self._instances["go_encoder"]
    
    def get_sequence_encoder(self) -> SequenceEncoder:
        """Get or create the sequence encoder instance."""
        if "sequence_encoder" not in self._instances:
            if self.config.use_mock_sequence_encoder:
                self._instances["sequence_encoder"] = MockSequenceEncoder(
                    seed=self.config.random_seed
                )
            else:
                self._instances["sequence_encoder"] = ProtBertEncoder(
                    device=self.config.sequence_device,
                    batch_size=self.config.sequence_batch_size,
                    max_length=self.config.sequence_max_length,
                    pooling=self.config.sequence_pooling,
                )
        return self._instances["sequence_encoder"]
    
    def get_pipeline(self) -> ProteinEmbeddingPipeline:
        """Get or create the pipeline instance with all dependencies."""
        if "pipeline" not in self._instances:
            self._instances["pipeline"] = ProteinEmbeddingPipeline(
                protein_fetcher=self.get_protein_fetcher(),
                go_encoder=self.get_go_encoder(),
                sequence_encoder=self.get_sequence_encoder(),
            )
        return self._instances["pipeline"]
    
    def reset(self):
        """Clear all cached instances."""
        self._instances.clear()


def create_pipeline(
    use_mocks: bool = False,
    go_pca_components: int = 50,
    device: Optional[str] = None,
    **kwargs
) -> ProteinEmbeddingPipeline:
    """
    Factory function to create a configured pipeline.
    
    Args:
        use_mocks: If True, use mock implementations (for testing)
        go_pca_components: Number of PCA components for GO embeddings
        device: Device for ProtBERT ('cuda', 'cpu', or None for auto)
        **kwargs: Additional configuration options
        
    Returns:
        Configured ProteinEmbeddingPipeline instance
    """
    config = PipelineConfig(
        use_mock_fetcher=use_mocks,
        use_mock_sequence_encoder=use_mocks,
        go_pca_components=go_pca_components,
        sequence_device=device,
        **kwargs
    )
    
    container = Container(config)
    return container.get_pipeline()


def create_test_pipeline(seed: int = 42) -> ProteinEmbeddingPipeline:
    """
    Create a pipeline with mock implementations for testing.
    
    Args:
        seed: Random seed for reproducibility
        
    Returns:
        Pipeline with mock fetcher and encoder
    """
    config = PipelineConfig(
        use_mock_fetcher=True,
        use_mock_sequence_encoder=True,
        random_seed=seed,
    )
    
    container = Container(config)
    return container.get_pipeline()
