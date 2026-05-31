# A better RAG system
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import chromadb
from ollama import embed

# Reading PDF
print("Reading PDF.....")
reader = PdfReader("../data/AI_Engineering_Book.pdf")
text = ""
for i, page in enumerate(reader.pages):
    page_text = page.extract_text()
    text += page_text

# Creating Chunks
print("Creating Chunks.....")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_text(text)
# chunks = chunks[:20]

# Creating Embeddings
print("Creating Embeddings.....")
embeddings = []
for i, chunk in enumerate(chunks):
    print("Creating chunk No.:", i)
    response = embed(
        model="qwen3-embedding:0.6b",
        input=chunk
    )
    embeddings.append(response["embeddings"][0])

# Creating ChromaDB
print("Creating ChromaDB.....")

chroma_client = chromadb.PersistentClient(
    path="../chroma_db"
)
try:
    chroma_client.delete_collection(
        name="rag_collection"
    )
except:
    pass

collection = chroma_client.create_collection(name="rag_collection")
print("Chunks:", len(chunks))
print("Embeddings:", len(embeddings))

for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
    print("Adding chunk number:", i)
    collection.add(
        ids=[str(i)],
        embeddings=[embedding],
        documents=[chunk]
    )
print("Ingestion Complete.....")
print("Stored Chunks : ", collection.count())
