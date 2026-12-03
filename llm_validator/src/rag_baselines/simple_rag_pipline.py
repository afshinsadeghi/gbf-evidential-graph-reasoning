from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss

# 1. Load encoder model

encoder = SentenceTransformer("all-MiniLM-L6-v2") 
#or best model
#encoder = SentenceTransformer("Qwen/Qwen3-Embedding-8B")

# 2. Index documents
docs = ["The Eiffel Tower is in Paris.", "Mount Everest is the tallest mountain."]
embeddings = encoder.encode(docs, convert_to_numpy=True)

# 3. Create FAISS index
index = faiss.IndexFlatL2(embeddings.shape[1])
index.add(embeddings)

# 4. Query
query = "Where is the Eiffel Tower?"
q_embedding = encoder.encode([query], convert_to_numpy=True)
print( embeddings.shape, q_embedding.shape)
D, I = index.search(q_embedding, k=1)
retrieved_docs = [docs[i] for i in I[0]]

# 5. Generate answer
generator = pipeline("text-generation", model="gpt2")
prompt = f"Context: {retrieved_docs[0]}\n\nQuestion: {query}\nAnswer:"
output = generator(prompt, max_new_tokens=50)
print(output[0]['generated_text'])