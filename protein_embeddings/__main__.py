"""
Command-line interface for the protein embeddings pipeline.
"""

import argparse
import logging
import sys
from pathlib import Path

from .container import Container, PipelineConfig


def setup_logging(verbose: bool = False):
    """Configure logging for the CLI."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Generate protein embeddings from UniProt IDs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with real UniProt data
  python -m protein_embeddings input_proteins.txt -o embeddings.npz
  
  # Use mock data for testing
  python -m protein_embeddings input_proteins.txt -o embeddings.npz --mock
  
  # Configure PCA components and use GPU
  python -m protein_embeddings input_proteins.txt -o embeddings.npz \\
      --pca-components 100 --device cuda
        """,
    )
    
    parser.add_argument(
        "input_file",
        type=str,
        help="Path to file containing UniProt IDs (one per line)",
    )
    
    parser.add_argument(
        "-o", "--output",
        type=str,
        default="protein_embeddings.npz",
        help="Output path for embeddings (default: protein_embeddings.npz)",
    )
    
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use mock implementations (for testing without API calls)",
    )
    
    parser.add_argument(
        "--pca-components",
        type=int,
        default=50,
        help="Number of PCA components for GO embeddings (default: 50)",
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default=None,
        help="Device for ProtBERT (default: auto-detect)",
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for sequence encoding (default: 8)",
    )
    
    parser.add_argument(
        "--pooling",
        type=str,
        choices=["mean", "cls", "max"],
        default="mean",
        help="Pooling strategy for sequence embeddings (default: mean)",
    )
    
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    
    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_args()
    setup_logging(args.verbose)
    
    logger = logging.getLogger(__name__)
    
    # Validate input file
    input_path = Path(args.input_file)
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        sys.exit(1)
    
    # Create configuration
    config = PipelineConfig(
        use_mock_fetcher=args.mock,
        use_mock_sequence_encoder=args.mock,
        go_pca_components=args.pca_components,
        sequence_device=args.device,
        sequence_batch_size=args.batch_size,
        sequence_pooling=args.pooling,
    )
    
    # Create container and pipeline
    container = Container(config)
    pipeline = container.get_pipeline()
    
    try:
        # Run pipeline
        logger.info(f"Processing proteins from: {input_path}")
        embeddings = pipeline.run(input_path, args.output)
        
        logger.info(f"Generated embeddings for {len(embeddings)} proteins")
        logger.info(f"Output saved to: {args.output}")
        
        # Print summary
        if embeddings:
            sample = embeddings[0]
            print(f"\nSummary:")
            print(f"  Proteins processed: {len(embeddings)}")
            print(f"  GO embedding dim: {sample.go_embedding.shape[0]}")
            print(f"  Sequence embedding dim: {sample.sequence_embedding.shape[0]}")
            print(f"  Combined embedding dim: {sample.combined_embedding.shape[0]}")
        
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
