# Set device for torch
DEVICE = "cpu"  # or "cpu"

# Quick start with defaults
from protein_embeddings.container import create_pipeline
pipeline = create_pipeline()
embeddings = pipeline.run("experiments/proteins.txt", "experiments/output.npz")

# Or with manual DI

#from protein_embeddings.pipeline import ProteinEmbeddingPipeline
#from protein_embeddings.uniprot_fetcher import UniProtFetcher
#from protein_embeddings.go_encoder import MultiHotPCAEncoder
#from protein_embeddings.sequence_encoder import ProtBertEncoder
#
#pipeline = ProteinEmbeddingPipeline(
#    protein_fetcher=UniProtFetcher(),
#    go_encoder=MultiHotPCAEncoder(n_components=50),
#    sequence_encoder=ProtBertEncoder(device=DEVICE),
#)
