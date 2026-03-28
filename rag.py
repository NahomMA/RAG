from sentence_transformers import SentenceTransformer
import numpy as np
import fitz ,os, json
from dotenv import load_dotenv
from inference import LLMinference
from cfg import model_cfg


load_dotenv()

def load_document(file_path):
    doc = fitz.open(file_path)
    text = "\n".join(page.get_text() for page in doc)
    doc.close()
    return text


def chunk_text(text, chunk_size=200, overlap=50):
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


class SimpleVectorStore:
    def __init__(self,embed_model):
        self.chunks = []
        self.embeddings = None
        self.embed_model = embed_model
    def add(self, chunks):
        self.chunks = chunks
        self.embeddings = self.embed_model.encode(chunks, show_progress_bar=True)
        print(f"Stored {len(chunks)} chunks, shape: {self.embeddings.shape}")

    def search(self, query, top_k=3):
        query_emb = self.embed_model.encode(query)
        sims = np.dot(self.embeddings, query_emb) / (
            np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(query_emb)
        )
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [(self.chunks[i], float(sims[i])) for i in top_idx]

def build_rag_prompt(query, store, top_k=3):
    results = store.search(query, top_k)
    context = "\n\n".join(
        f"[{i+1}] {chunk}" for i, (chunk, _) in enumerate(results)
    )
    prompt = f"Context:\n{context}\n\nQuestion: {query}"
    return prompt, results

rag_queries = [
    "What is DCInject and how does it attack PFL systems?",

    "What attack success rates did DCInject achieve on GTSRB and CIFAR-10?",

    "How does DCInject perform against the I-BAU defense on VGG-16?",

    "What datasets and models were used in the experiments?",

    "How does the adaptive variant differ from the frequency-only variant?",
]

ground_truths = [
    "DCInject is a frequency-domain backdoor attack for PFL that removes "
    "portions of the DC component and replaces them with Gaussian-distributed "
    "samples, creating triggers that alter global feature representations.",

    "DCInject-Adaptive achieved 100% ASR on GTSRB and 96.83% ASR on CIFAR-10 "
    "while maintaining clean accuracy above 96% and 82% respectively.",

    "On VGG-16 under I-BAU, DCInject-Adaptive retains 90.30% ASR "
    "(-7.90 pts from 98.20%) vs BadNet's 58.56% (-39.68 pts from 98.24%).",

    "Four datasets: CIFAR-10, CIFAR-100, SVHN, GTSRB. "
    "Primary model: ResNet-10. VGG-16 used additionally for defense evaluation.",

    "The adaptive variant adds perceptual weighting (Whvs), frequency-selective "
    "masking (Mfreq), and texture-aware scaling (S). On CIFAR-10 it improves "
    "ASR from 93.54% (frequency-only) to 96.83%.",
]

RAG_SYSTEM = (
    "Answer the question using ONLY the provided context. "
    "Cite passages as [1], [2], etc. "
    "If the context doesn't contain the answer, say 'Not found in context.'"
)
NO_RAG_SYSTEM = "You are a helpful assistant. Be concise."


# ---------- initialize ----------
HF_TOKEN = os.getenv("HF_TOKEN")
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

llm_inf = LLMinference(model_id, HF_TOKEN)
model_embed = SentenceTransformer("all-MiniLM-L6-v2")

# load & chunk
raw_text = load_document(os.path.join(os.path.dirname(__file__), "documents", "DC_Inject.pdf"))
print(f"Document loaded: {len(raw_text.split())} words")

chunks = chunk_text(raw_text)
store = SimpleVectorStore(model_embed)
store.add(chunks)


# ---------- Problem 2e-f: query embedding + retrieval ----------
print("\n" + "="*60)
print("PROBLEM 2e-f: QUERY EMBEDDING & RETRIEVED CHUNKS")
print("="*60)

retrieval_records = []
for i, q in enumerate(rag_queries):
    query_emb = model_embed.encode(q)
    results = store.search(q, top_k=3)

    print(f"\nQuery {i+1}: {q}")
    print(f"  Query embedding dim: {query_emb.shape[0]}, norm: {np.linalg.norm(query_emb):.4f}")

    chunk_records = []
    for j, (chunk, score) in enumerate(results):
        print(f"  [{j+1}] sim={score:.4f}")
        print(f"       {chunk[:200]}...")
        chunk_records.append({
            "rank": j + 1,
            "similarity": round(score, 4),
            "chunk_preview": chunk[:300],
            "chunk_word_count": len(chunk.split()),
        })

    record = {
        "query": q,
        "embedding_dim": int(query_emb.shape[0]),
        "embedding_norm": round(float(np.linalg.norm(query_emb)), 4),
        "top_k": 3,
        "retrieved_chunks": chunk_records,
    }
    retrieval_records.append(record)

with open("results/problem2_retrieval.jsonl", "w") as f:
    for r in retrieval_records:
        f.write(json.dumps(r) + "\n")
print(f"\nSaved {len(retrieval_records)} retrieval results to results/problem2_retrieval.jsonl")


# ---------- Problem 4c: chunk size & overlap effect ----------
print("\n" + "="*60)
print("PROBLEM 4c: CHUNK SIZE & OVERLAP COMPARISON")
print("="*60)

weak_queries = [rag_queries[1], rag_queries[4]]
chunk_configs = [
    (100, 25),
    (200, 50),
    (300, 100),
    (400, 150),
]

chunk_experiment = []
for size, overlap in chunk_configs:
    test_chunks = chunk_text(raw_text, chunk_size=size, overlap=overlap)
    test_store = SimpleVectorStore(model_embed)
    test_store.add(test_chunks)

    config_results = {"chunk_size": size, "overlap": overlap, "num_chunks": len(test_chunks), "queries": []}
    print(f"\n--- chunk_size={size}, overlap={overlap} → {len(test_chunks)} chunks ---")

    for q in weak_queries:
        results = test_store.search(q, top_k=3)
        top_sim = results[0][1]
        avg_sim = np.mean([s for _, s in results])
        print(f"  Q: {q[:60]}...  top1_sim={top_sim:.4f}  avg_sim={avg_sim:.4f}")
        config_results["queries"].append({
            "query": q,
            "top1_sim": round(top_sim, 4),
            "avg_top3_sim": round(float(avg_sim), 4),
        })
    chunk_experiment.append(config_results)

with open("results/problem4c_chunk_experiment.jsonl", "w") as f:
    for r in chunk_experiment:
        f.write(json.dumps(r) + "\n")
print(f"\nSaved chunk experiment to results/problem4c_chunk_experiment.jsonl")


# ---------- Problem 3b-d: grounded vs ungrounded ----------
print("\n" + "="*60)
print("PROBLEM 3: GROUNDED vs UNGROUNDED")
print("="*60)

results_all = []
cfg = {**model_cfg, "temperature": 0.3, "top_p": 0.9, "do_sample": True}

for i, (q, truth) in enumerate(zip(rag_queries, ground_truths)):
    rag_prompt, retrieved = build_rag_prompt(q, store)

    # (b) with retrieval
    grounded = llm_inf.generate_response(
        RAG_SYSTEM, rag_prompt, llm_inf.model, llm_inf.tokenizer, cfg
    )
    # (c) without retrieval
    ungrounded = llm_inf.generate_response(
        NO_RAG_SYSTEM, q, llm_inf.model, llm_inf.tokenizer, cfg
    )

    record = {
        "query": q,
        "ground_truth": truth,
        "grounded": grounded.strip(),
        "ungrounded": ungrounded.strip(),
        "retrieved_chunks": [c[:200] for c, _ in retrieved],
        "similarities": [round(s, 3) for _, s in retrieved],
    }
    results_all.append(record)

    print(f"\nQ{i+1}: {q}")
    print(f"  TRUTH:       {truth[:200]}")
    print(f"  WITH RAG:    {grounded.strip()[:200]}")
    print(f"  WITHOUT RAG: {ungrounded.strip()[:200]}")

# save
with open("results/rag_results.jsonl", "w") as f:
    for r in results_all:
        f.write(json.dumps(r) + "\n")
print(f"\nSaved {len(results_all)} results to results/rag_results.jsonl")


