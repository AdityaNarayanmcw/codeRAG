import json
import os
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

# Create datastore directory
os.makedirs('datastore', exist_ok=True)

# Load datasets
he, mbpp = [], []
try:
    with open('data/humaneval.json', 'r') as f:
        he = json.load(f)
except Exception as e:
    print(f"Error loading HumanEval: {e}")
try:
    with open('data/mbpp.json', 'r') as f:
        mbpp = json.load(f)
except Exception as e:
    print(f"Error loading MBPP: {e}")

# Validate datasets
if not he or not mbpp:
    print("One or both datasets are empty. Exiting.")
    exit(1)

# Build corpus
corpus = []
canonical_docs = {"humaneval": [], "mbpp": []}
doc_id = 0
existing_texts = set()

# HumanEval
for i, ex in enumerate(he):
    if not all(key in ex for key in ['prompt', 'canonical_solution']):
        print(f"Skipping invalid HumanEval entry {i}: missing required fields")
        continue
    doc = f"Problem: {ex['prompt']}\nSolution: {ex['canonical_solution']}"
    if doc not in existing_texts:
        corpus.append({"id": doc_id, "text": doc})
        canonical_docs["humaneval"].append({"id": i, "prompt": ex["prompt"], "canonical_doc_id": doc_id})
        existing_texts.add(doc)
        doc_id += 1

# MBPP
for i, ex in enumerate(mbpp):
    if not all(key in ex for key in ['text', 'code']):
        print(f"Skipping invalid MBPP entry {i}: missing required fields")
        continue
    doc = f"Problem: {ex['text']}\nSolution: {ex['code']}"
    if doc not in existing_texts:
        corpus.append({"id": doc_id, "text": doc})
        canonical_docs["mbpp"].append({"id": i, "text": ex["text"], "canonical_doc_id": doc_id})
        existing_texts.add(doc)
        doc_id += 1

# Save text corpus
try:
    with open('datastore/corpus.jsonl', 'w') as f:
        for doc in corpus:
            f.write(json.dumps(doc) + '\n')
except Exception as e:
    print(f"Error saving corpus.jsonl: {e}")
    exit(1)

# Save canonical docs
try:
    with open('datastore/canonical_docs.json', 'w') as f:
        json.dump(canonical_docs, f, indent=2)
except Exception as e:
    print(f"Error saving canonical_docs.json: {e}")
    exit(1)

# Build vector database with FAISS
try:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    texts = [doc['text'] for doc in corpus]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)  # L2 distance for similarity search
    index.add(embeddings.astype(np.float32))
    
    # Save FAISS index
    faiss.write_index(index, 'datastore/corpus_index.faiss')
    print(f"Vector database built: {index.ntotal} embeddings saved to datastore/corpus_index.faiss")
except Exception as e:
    print(f"Error building vector database: {e}")
    exit(1)

# Estimate and print corpus size
corpus_size = os.path.getsize('datastore/corpus.jsonl') / (1024 * 1024)  # Size in MB
print(f"Datastore built: {len(corpus)} docs (~{corpus_size:.2f}MB). Canonical map and vector index saved.")