# in this rag, code for chunking is included
from sentence_transformers import SentenceTransformer
from transformers import pipeline
import faiss
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import Document,MediaResource

class EmbeddIndexerRAG:
    """
    This class implements the Qwen RAG model using FAISS for vector search.
    It is designed to work with the Qwen model and FAISS for efficient retrieval.
    """

    def __init__(self, model_name: str, chunk_size: int, chunk_overlap:  int , top_k = 2, index_path: str = ""):
        """
        Initializes the Qwen FAISS RAG model.

        :param model_name: The name of the Qwen model to use.
        :param index_path: The path to the FAISS index file.
        """
        self.model_name = model_name
        if self.model_name == "Qwen/Qwen3-Embedding-8B":
            self.embedding_size = 4096  # Qwen3-Embedding-8B has an embedding size of 4096
        elif self.model_name == "Qwen/Qwen3-Embedding-0.6B":
            self.embedding_size = 1024  # Qwen3-Embedding-0.6B has an embedding size of 1024
        elif self.model_name == "all-MiniLM-L6-v2":
            self.embedding_size = 384  # all-MiniLM-L6-v2 has an embedding size of 384
        else:
            self.embedding_size = 1024  # Default to 1024 if model is unknown
        self.encoder = SentenceTransformer(model_name)
        self.index = None
        print(chunk_size,chunk_overlap)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.top_k = top_k
        self.chunks = []
        # Load the model and index here

class QwenFaissRAG(EmbeddIndexerRAG):
    """
    This class extends EmbeddIndexerRAG to implement the Qwen RAG model with FAISS.
    It provides methods for loading the model, indexing documents, and retrieving answers.
    """

    def __init__(self, model_name: str = "Qwen/Qwen3-Embedding-8B",chunk_size: int= 512, chunk_overlap : int = 0, top_k = 2, index_path: str = ""):
        """
        Initializes the QwenFaissRAG with the specified model and index path.

        :param model_name: The name of the Qwen model to use.
        :param index_path: The path to the FAISS index file.
        """
        super().__init__(model_name, chunk_size,chunk_overlap, top_k, index_path)
        # Additional initialization if needed
        self.index = faiss.IndexFlatL2(self.embedding_size)  # Assuming 768 is the embedding dimension for Qwen3-Embedding-8B

    def chunk_documents(self, documents):

        chunks = []
        for sentence in documents:
            #chunks += [sentence[i:i + self.chunk_size] for i in range(0, len(sentence), self.chunk_size)] # to consider chunk_overlap, you can use the following line instead:
            chunks += [sentence[i:i + self.chunk_size] for i in range(0, len(sentence), self.chunk_size - self.chunk_overlap)]
    
        #nodes = self.splitter.get_nodes_from_documents(documents) 
        self.chunks = chunks
        #print("chunks",chunks)  
        return self.chunks

    def index_chunks(self, chunks):
        self.chunks = chunks
        embeddings = self.encoder.encode(chunks, convert_to_numpy=True)
        self.index.add(embeddings)

    def retrieve(self, query):
        # Retrieve nodes based on the query
        q_embedding = self.encoder.encode([query], convert_to_numpy=True)
        D, I = self.index.search(q_embedding, k=min(self.top_k, len(self.chunks)))
        
        # Filter out invalid indices
        valid_indices = [i for i in I[0] if i >= 0 and i < len(self.chunks)]
        
        # Get the retrieved nodes
        retrieved_nodes = [self.chunks[i] for i in valid_indices]
        
        # If no valid nodes were retrieved, return an empty list
        if not retrieved_nodes:
            print(f"Warning: No valid chunks retrieved for query: {query}")
            return []
            
        return retrieved_nodes
    
def test_rag_with_chunking():
        # Example usage
    #q_rag = QwenFaissRAG(model_name="Qwen/Qwen3-Embedding-8B", chunk_size=6)
    q_rag = QwenFaissRAG(model_name="all-MiniLM-L6-v2", chunk_size=40, chunk_overlap= 10, top_k=1) # chunk_overlap = chunk_size // 2
    
    texts =  ["The Eiffel Tower is in Paris.", "Mount Everest is the tallest mountain."]
    #documents = []
    #for i, t in enumerate(texts):
    #    documents.append(Document(text_resource= MediaResource(text = t), metadata={"source": f"test_data_{i}"}))
    #print( "Documents:", documents)  # Display the text resources of the document
    chunks = q_rag.chunk_documents(texts)
    q_rag.index_chunks(chunks)
    retrieved_nodes = q_rag.retrieve("Where is the Eiffel Tower?")
    print("Retrieved Nodes:", retrieved_nodes)
    # Output the retrieved nodes
    for node in retrieved_nodes:
        print(node)


    
def test_rag_without_chunking():
    # Example usage
    # model_name="Qwen/Qwen3-Embedding-8B"
    q_rag = QwenFaissRAG(model_name="all-MiniLM-L6-v2", top_k=1) # chunk_overlap = chunk_size // 2
    texts =  ["The Eiffel Tower is in Paris.", "Mount Everest is the tallest mountain."]
    q_rag.nodes =texts
    q_rag.index_nodes(texts)
    retrieved_nodes = q_rag.retrieve("Where is the Eiffel Tower?")
    print("Retrieved Nodes:", retrieved_nodes)
    # Output the retrieved nodes
    for node in retrieved_nodes:
        print(node)

if __name__ == "__main__":
    test_rag_with_chunking()
    #test_rag_without_chunking()
