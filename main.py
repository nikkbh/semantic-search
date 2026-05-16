import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader 
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

file_path = "nke-10k-2023.pdf"

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Loading a PDF document into list of Document objects 
print("Loading PDF...")
loader = PyPDFLoader(file_path)
docs = loader.load()
print(f"✓ Loaded {len(docs)} documents")

# Splitting the documents recursively to create partitions of set chunk size with optimal overlap size to avoid context loss between partitions
print("Splitting documents...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200, 
    add_start_index=True
)
chunks = splitter.split_documents(docs)
print(f"✓ Split into {len(chunks)} chunks")

# Embedding Model to be used which will convert each chunk to a vector
print("Initializing embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2",
    encode_kwargs={"normalize_embeddings": True},
)
print("✓ Embedding model ready")

# Initializing the vector store with the embedding model
# Each vector is stored in an in-memory index along side the chunk text and its metadata
print("Adding documents to vector store...")
vector_store = InMemoryVectorStore(embedding_model)
ids = vector_store.add_documents(documents=chunks)
print(f"✓ Embeddings complete! Added {len(ids)} documents")

# simple vector similarity search
results = vector_store.similarity_search_with_score(
    "How many distribution centers does Nike have outside of the US?"
)
doc, score = results[0]

print(f"Score: {score}\n")
print(doc)

# Retrievers
# retriever  = vector_store.as_retriever(
#     search_type="similarity",
#     search_kwargs={"k": 1}
# )

# results = retriever.batch(
#     [
#         "How many distribution centers does Nike have in the US?",
#         "When was Nike incorporated?",
#     ],
# )

# for i, result in enumerate(results):
#     print(f"\nQuery {i+1}:")
#     for doc in result:
#         print(f"  - {doc.page_content[:200]}...")  # First 200 chars
