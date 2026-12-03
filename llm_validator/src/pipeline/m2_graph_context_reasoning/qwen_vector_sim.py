# in this rag, code for chunking is included
from sentence_transformers import SentenceTransformer
import torch.nn as nn
import torch
from pathlib import Path


class QwenEmbedd:
    """
    This class implements the Qwen RAG model using FAISS for vector search.
    It is designed to work with the Qwen model and FAISS for efficient retrieval.
    """

    def __init__(self, model_name: str):
        """
        Initializes the Qwen FAISS RAG model.

        :param model_name: The name of the Qwen model to use.
        :param index_path: The path to the FAISS index file.
        """
        self.model_name = model_name
        if self.model_name == "Qwen/Qwen3-Embedding-8B":
            self.embedding_size = 4096  # Qwen3-Embedding-8B has an embedding size of 768
        elif self.model_name == "all-MiniLM-L6-v2":
            self.embedding_size = 384  # all-MiniLM-L6-v2 has an embedding size of 384
        elif self.model_name == "Qwen/Qwen3-Embedding-0.6B":
            self.embedding_size = 1024  # Qwen3-Embedding-0.6B has an embedding size of 1024
        elif self.model_name == "Qwen/Qwen3-Embedding-4B":
            self.embedding_size = 2560  # Qwen3-Embedding-4B has an embedding size of 2560
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
        self.encoder = SentenceTransformer(model_name)
        self.embeddings_cache = {}
        
        self.cache_path_addr = "text_embeddings_cache.pt"
        cache_path = Path(self.cache_path_addr )
        if cache_path.exists():
            self.embeddings_cache = torch.load(self.cache_path_addr)
            print("Loaded embeddings cache with", len( self.embeddings_cache), "items.", file=__import__('sys').stderr)
        # Load the model and index here
        self.update_cache = False
    
    def encode_(self, texts):
        if self.embeddings_cache.get(tuple(texts), None):
            return self.embeddings_cache[tuple(texts)]
        else:
            #print("not found text in cache", texts)
            embeddings = self.encoder.encode(texts, convert_to_numpy=False, show_progress_bar = False)
            self.embeddings_cache[tuple(texts)] = embeddings
            self.update_cache = True
            return embeddings
        
    def save_cache(self):
        if self.update_cache:
            torch.save( self.embeddings_cache, self.cache_path_addr)
            print("Saved embeddings cache with", len( self.embeddings_cache), "items.", file=__import__('sys').stderr)
        self.update_cache = False


class VectorSim(QwenEmbedd):
    """
    This class extends EmbeddIndexerRAG to implement the Qwen RAG model with FAISS.
    It provides methods for loading the model, indexing documents, and retrieving answers.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-8B",
                 default_threshold: float = 0.72):
        """
        Initializes the QwenFaissRAG with the specified model and index path.

        :param model_name: The name of the Qwen model to use.
        :param default_threshold: Similarity threshold used by are_same() when
            no per-call override is passed. Lowering below 0.72 broadens
            matching (more triples retrieved, at some precision cost); raising
            tightens it. Default kept at 0.72 for backward compatibility.
        """
        super().__init__(model_name)
        self._default_threshold = float(default_threshold)


    def compare(self, text1, text2):
        # Retrieve nodes based on the query
        try:
            q_embedding1 = self.encode_([text1])
            q_embedding2 = self.encode_([text2])
            sim = nn.CosineSimilarity(dim=0, eps=1e-6)(q_embedding1[0], q_embedding2[0])
            return sim.item()
        except Exception as e:
            print("Error encoding texts:", e, file=__import__('sys').stderr)
            return 1e-6

    def are_same(self, text1, text2, threshold = None):
        """Returns True iff cosine similarity(text1, text2) >= threshold.

        threshold defaults to self._default_threshold (0.72 unless the
        VectorSim was constructed with a different default_threshold).
        """
        thr = self._default_threshold if threshold is None else float(threshold)
        sim = self.compare( text1, text2)
        if sim < thr:
            return False
        else:
            return True
    
def test_embedd_sim(model_name):
        # Example usage
    embedd_compare = VectorSim(model_name= model_name)
    texts =  ["Paris.", "capital of France"] #0.81
    texts =  ["Donald Trump", "Mr. President"] #0.86
    print("Texts:", texts)
    sim = embedd_compare.compare(texts[0], texts[1])
    print("Similarity:", sim)
    are_same = embedd_compare.are_same(texts[0], texts[1], threshold=0.81)
    print("Are Same:", are_same)
    # Expected: Are Same: True

def test_embedd_sim2(model_name):
    embedd_compare = VectorSim(model_name= model_name)
    
    texts =  ["Football Club.", "Manchester United"]
    print("Texts:", texts)
    sim = embedd_compare.compare(texts[0], texts[1])
    print("Similarity:", sim)
    are_same = embedd_compare.are_same(texts[0], texts[1], threshold=0.6)
    print("Are Same:", are_same)
    # Expected: Are Same: True

def test_embedd_sim3(model_name):
    embedd_compare = VectorSim(model_name= model_name)
    
    texts =  ["Book", "Film"]
    print("Texts:", texts)
    sim = embedd_compare.compare(texts[0], texts[1])
    print("Similarity:", sim)
    are_same = embedd_compare.are_same(texts[0], texts[1], threshold=0.6)
    print("Are Same:", are_same)
    # Expected: Are Same: False

if __name__ == "__main__":
    #test_rag_with_chunking()
    model_name="all-MiniLM-L6-v2"
    model_name="Qwen/Qwen3-Embedding-0.6B"
    test_embedd_sim(model_name)
    test_embedd_sim2(model_name)
    test_embedd_sim3(model_name)