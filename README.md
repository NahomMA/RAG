# Inference & RAG with LLaMA 3-8B
Decoding experiments and a minimal retrieval-augmented generation pipeline using LLaMA 3-8B-Instruct (4-bit quantized).

## Structure

```
cfg.py            # sampling hyperparameters
inference.py      # LLM loader + batch inference across (T, top-p) grid
rag.py            # PDF loading, chunking, embedding, retrieval, grounded vs ungrounded generation
documents/        # source PDF for RAG
results/          # JSONL outputs
```

## Setup

```bash
uv sync
```

Create `.env`:
```
HF_TOKEN=your_huggingface_token
```

## Usage

Inference (decoding experiments):
```bash
uv run inference.py
```

RAG pipeline:
```bash
uv run rag.py
```

## Key Details

- **Model**: `meta-llama/Meta-Llama-3-8B-Instruct`, 4-bit via BitsAndBytes
- **Embeddings**: `all-MiniLM-L6-v2` (384-dim)
- **Chunking**: word-level sliding window (200 words, 50 overlap)
- **Retrieval**: cosine similarity, top-3 chunks
