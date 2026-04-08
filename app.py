from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

# Load document
loader = TextLoader("Sample.txt")
documents = loader.load()

# Split into chunks
text_splitter = CharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
texts = text_splitter.split_documents(documents)

# Create embeddings using a local HuggingFace model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Store in local FAISS vector database 
vectorstore = FAISS.from_documents(texts, embeddings)

#retriever
retriever = vectorstore.as_retriever()

llm = Ollama(model="llama3.2")

# RAG pipeline
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever
)

# Query
query = input("query: ")
result = qa.invoke({"query": query})

print(result["result"])