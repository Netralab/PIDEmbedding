# Protein Embeddings Pipeline

A modular, dependency-injection based pipeline for generating protein embeddings from UniProt IDs using GO terms and ProtBERT sequence embeddings.

## Features

- **Modular Architecture**: Clean separation of concerns with dependency injection
- **GO Term Encoding**: Multi-hot encoding with PCA dimensionality reduction
- **Sequence Encoding**: ProtBERT embeddings from HuggingFace Transformers
- **Configurable**: Easy to swap components and configure parameters
- **Testable**: Comprehensive test suite with mock implementations

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd protein_embeddings

# Install dependencies
pip install -r requirements.txt

# Or install as a package
pip install -e .
```

## Quick Start

### Command Line

```bash
# Basic usage
python -m protein_embeddings proteins.txt -o embeddings.npz

# With mock data (for testing)
python -m protein_embeddings proteins.txt -o embeddings.npz --mock

# Configure options
python -m protein_embeddings proteins.txt -o embeddings.npz \
    --pca-components 100 \
    --device cuda \
    --batch-size 16
```

### Python API

```python
from protein_embeddings.container import create_pipeline

# Create a pipeline with default settings
pipeline = create_pipeline()

# Run the pipeline
embeddings = pipeline.run("proteins.txt", "output.npz")

# Access individual embeddings
for emb in embeddings:
    print(f"{emb.uniprot_id}: combined dim = {emb.combined_embedding.shape}")
```

### Custom Configuration

```python
from protein_embeddings.container import Container, PipelineConfig

# Create custom configuration
config = PipelineConfig(
    go_pca_components=100,
    sequence_device="cuda",
    sequence_batch_size=16,
    sequence_pooling="mean",
)

# Create container and get pipeline
container = Container(config)
pipeline = container.get_pipeline()

# Run pipeline
embeddings = pipeline.run("proteins.txt")
```

### Manual Dependency Injection

```python
from protein_embeddings.pipeline import ProteinEmbeddingPipeline
from protein_embeddings.uniprot_fetcher import UniProtFetcher
from protein_embeddings.go_encoder import MultiHotPCAEncoder
from protein_embeddings.sequence_encoder import ProtBertEncoder

# Create components
fetcher = UniProtFetcher(timeout=60, max_retries=5)
go_encoder = MultiHotPCAEncoder(n_components=50)
seq_encoder = ProtBertEncoder(device="cuda", pooling="mean")

# Inject dependencies
pipeline = ProteinEmbeddingPipeline(
    protein_fetcher=fetcher,
    go_encoder=go_encoder,
    sequence_encoder=seq_encoder,
)

# Run pipeline
proteins = pipeline.fetch_proteins(["P00533", "P04637"])
go_embeddings = pipeline.generate_go_embeddings()
seq_embeddings = pipeline.generate_sequence_embeddings()
```

## Input Format

The input file should contain UniProt accession IDs, one per line:

```text
# Comments start with #
P00533
P04637
P38398
```

## Output Format

Embeddings are saved as `.npz` files containing:
- `uniprot_ids`: Array of UniProt IDs
- `combined_embeddings`: Concatenated GO + sequence embeddings
- `go_embeddings`: GO term embeddings (after PCA)
- `sequence_embeddings`: ProtBERT sequence embeddings

```python
import numpy as np

# Load embeddings
data = np.load("embeddings.npz")
ids = data["uniprot_ids"]
embeddings = data["combined_embeddings"]
```

## Architecture

```
protein_embeddings/
├── __init__.py           # Package initialization
├── __main__.py           # CLI entry point
├── models.py             # Data models (Protein, ProteinEmbedding)
├── interfaces.py         # Abstract interfaces for DI
├── uniprot_fetcher.py    # UniProt API client
├── go_encoder.py         # GO term encoding (multi-hot + PCA)
├── sequence_encoder.py   # ProtBERT sequence encoding
├── pipeline.py           # Main orchestration pipeline
└── container.py          # Dependency injection container
```

### Components

| Component | Interface | Implementations |
|-----------|-----------|-----------------|
| Protein Fetcher | `ProteinFetcher` | `UniProtFetcher`, `MockProteinFetcher` |
| GO Encoder | `GOEncoder` | `MultiHotPCAEncoder`, `IdentityGOEncoder` |
| Sequence Encoder | `SequenceEncoder` | `ProtBertEncoder`, `MockSequenceEncoder` |

## Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=protein_embeddings

# Skip slow integration tests
pytest -m "not slow"

# Run only unit tests
pytest -m "not integration"
```

## Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `go_pca_components` | 50 | Number of PCA components for GO embeddings |
| `go_min_variance` | None | Minimum variance ratio to explain |
| `sequence_device` | auto | Device for ProtBERT (cuda/cpu) |
| `sequence_batch_size` | 8 | Batch size for sequence encoding |
| `sequence_max_length` | 1024 | Maximum sequence length |
| `sequence_pooling` | mean | Pooling strategy (mean/cls/max) |

## API Reference

### ProteinEmbeddingPipeline

Main pipeline class for generating embeddings.

```python
pipeline = ProteinEmbeddingPipeline(
    protein_fetcher=fetcher,
    go_encoder=go_encoder,
    sequence_encoder=seq_encoder,
)

# Methods
pipeline.load_proteins_from_file(filepath)
pipeline.fetch_proteins(uniprot_ids)
pipeline.generate_go_embeddings(proteins=None)
pipeline.generate_sequence_embeddings(proteins=None)
pipeline.generate_combined_embeddings(proteins=None)
pipeline.run(filepath, output_path=None)
pipeline.save_embeddings(embeddings, output_path)
```

### UniProtFetcher

Fetches protein data from UniProt API.

```python
fetcher = UniProtFetcher(
    timeout=30,
    max_retries=3,
    delay_between_requests=0.1,
)

protein = fetcher.fetch("P00533")
proteins = fetcher.fetch_batch(["P00533", "P04637"])
```

### MultiHotPCAEncoder

Encodes GO terms using multi-hot encoding + PCA.

```python
encoder = MultiHotPCAEncoder(
    n_components=50,
    min_variance_ratio=None,
)

encoder.fit(proteins)
embeddings = encoder.transform(proteins)
# or
embeddings = encoder.fit_transform(proteins)
```

### ProtBertEncoder

Encodes sequences using ProtBERT.

```python
encoder = ProtBertEncoder(
    device="cuda",
    batch_size=8,
    max_length=1024,
    pooling="mean",
)

embedding = encoder.encode("MKTVRQERLK...")
embeddings = encoder.encode_batch(["MKTV...", "ERLK..."])
```

## License

MIT License
