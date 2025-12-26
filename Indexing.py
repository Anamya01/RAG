# RAG INDEXING
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# LOADING DOCS
load_dotenv()
path = Path(__file__).parent / "Test.pdf"
loader = PyPDFLoader(path)
docs = loader.load()

# CHUNKING DOCS

text_splitters = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitters.split_documents(docs)

# CREATING EMBEDDINGS

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    task_type="retrieval_document"
)

# STORING IN VECTOR DB

vector_db = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url="http://localhost:6333",
    collection_name="my_documents"
)

print(f"Indexing done so fine")







