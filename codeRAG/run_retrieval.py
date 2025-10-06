
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, models

# --- Load corpus ---
try:
    corpus = [json.loads(line) for line in open("datastore/corpus.jsonl", "r")]
    print(f"Loaded {len(corpus)} documents from corpus.")
except Exception as e:
    print(f"Error loading corpus: {e}")
    exit(1)

# --- Build CodeBERT SentenceTransformer ---
word_embedding_model = models.Transformer("microsoft/codebert-base")
pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

# --- Encode corpus ---
texts = [doc["text"] for doc in corpus]
embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

# --- Build FAISS index ---
dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)

# --- Save index and embeddings ---
faiss.write_index(index, "datastore/corpus_index.faiss")
np.save("datastore/corpus_embeddings.npy", embeddings)

print(f"✅ FAISS index built and saved. Embedding dimension: {dim}")
