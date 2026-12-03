# this code is for the bm25 retriever includes chunking into nodes and sotarage of the retriever index and corpus of chunked nodes and reading the rietriever index from the disk
# it is set to retuern top 2  nodes for the query
# code for ranking documents is hidden.

# bm25  setup docs from https://docs.llamaindex.ai/en/stable/examples/retrievers/bm25_retriever/

#from llama_index.core import Settings
#from llama_index.llms.openai import OpenAI
#from llama_index.embeddings.openai import OpenAIEmbedding

# wget 'https://raw.githubusercontent.com/run-llama/llama_index/main/docs/docs/examples/data/paul_graham/paul_graham_essay.txt' -O 'test_data/paul_graham_essay.txt'
# in mac: curl -O 'https://raw.githubusercontent.com/run-llama/llama_index/main/docs/docs/examples/data/paul_graham/paul_graham_essay.txt'


from llama_index.core import SimpleDirectoryReader


from llama_index.core.node_parser import SentenceSplitter
from llama_index.retrievers.bm25 import BM25Retriever
import Stemmer


class bm25_rag:
    def __init__(self, top_k = 2):
        self.splitter = SentenceSplitter(chunk_size=512)
        self.top_k = top_k
        return

    def chunk_documents(self, texts):
        # Initialize the settings for LLM and embeddings# initialize node parser
        nodes = self.splitter.get_nodes_from_documents(texts)
        print("nodes[0]: ", nodes[0])
        return nodes
        
    def index_nodes(self, nodes, out_dir):    
        self.bm25_retriever = BM25Retriever.from_defaults(
            nodes=nodes,
            similarity_top_k= self.top_k,
            # Optional: We can pass in the stemmer and set the language for stopwords
            # This is important for removing stopwords and stemming the query + text
            # The default is english for both
            stemmer=Stemmer.Stemmer("english"),
            language="english",
        )
        self.bm25_retriever.persist(out_dir)
        return  self.bm25_retriever


    def load_retriever(self, dir):
        # Load the retriever from the persisted directory
        self.bm25_retriever = BM25Retriever.from_persist_dir(dir)
        return self.bm25_retriever

    def retrieve(self, query):
        # Retrieve nodes based on the query
        retrieved_nodes = self.bm25_retriever.retrieve(query)
        return retrieved_nodes

# now testing the retriever
# to show the nodes retrieved, we will use the display_source_node function
from llama_index.core.response.notebook_utils import display_source_node

def test_process_bm25_rag():
    bm25 = bm25_rag()
    # load documents
    documents = SimpleDirectoryReader("./test_data").load_data()
    # print("documents: ", documents[0].text_resource.text[:1000])  # Display first 1000 characters of the first document
    
    nodes = bm25.chunk_documents(documents)
    bm25.index_nodes(nodes, out_dir="bm25_tmp/bm25_retriever")
    return bm25

def test_load_run_bm25_rag():
    bm25 = bm25_rag()
    # load retriever 
    bm25.load_retriever("bm25_tmp/bm25_retriever")

    # test 1
    print("similary top k: ", bm25.bm25_retriever.similarity_top_k)
    print("similarity score is shown after each node")
    q1 = "What happened at Viaweb and Interleaf?"
    print("query1: ", q1)
    
    retrieved_nodes = bm25.retrieve(q1)
    for node in retrieved_nodes:
        print("node: ", node)
        #display_source_node(node, source_length=5000)

    #test 2
    q2 = "What did the author do after RISD?"
    print("query2: ", q2)
    retrieved_nodes = bm25.retrieve(q2)
    for node in retrieved_nodes:
        print("node: ", node)
        #display_source_node(node, source_length=5000)


if __name__ == "__main__":
    test_process_bm25_rag()
    test_load_run_bm25_rag()


# to run the test, run the following command:
# python bm25_rag.py
# to install the required packages, run the following command:
#llama-index
#llama-index-retrievers-bm25



