<img width="1536" height="1024" alt="file_00000000bbc472079c09b0b9651820ab" src="https://github.com/user-attachments/assets/8f5877da-2507-4b79-b29c-41d54e08690c" />

Here is a simple and clean Python example showing how to store documents in a vector database (ChromaDB) using embeddings.
---
✅ Python Example – Store Documents in Vector DB (Chroma + OpenAI Embeddings)

✔ Steps covered:

1. Load documents
2. Chunk text
3. Generate embeddings
4. Store in vector DB with metadata
---
🔹 Install libraries
pip install chromadb openai tiktoken
pip install fastapi uvicorn chromadb openai python-multipart tiktoken


📄 main.py — Full FastAPI App

from fastapi import FastAPI, UploadFile, File
from chromadb import Client
from chromadb.config import Settings
from openai import OpenAI
import tiktoken

# ----------------------------
# Initialize Clients
# ----------------------------
openai_client = OpenAI(api_key="YOUR_OPENAI_API_KEY")
chroma_client = Client(Settings(chroma_db_impl="duckdb+parquet", 
                                persist_directory="vector_db"))

collection = chroma_client.get_or_create_collection("documents")

app = FastAPI()
# ----------------------------
# Helper Functions
# ----------------------------
def chunk_text(text, max_tokens=300):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)

    chunks = []
    for i in range(0, len(tokens), max_tokens):
        chunk = tokens[i:i + max_tokens]
        chunks.append(tokenizer.decode(chunk))

    return chunks


def embed(text: str):
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding


# ----------------------------
# Upload & Store in VectorDB
# ----------------------------
@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    text = (await file.read()).decode("utf-8")
    chunks = chunk_text(text)

    ids = []
    embeddings = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        vector = embed(chunk)
        ids.append(f"{file.filename}_chunk_{i}")
        embeddings.append(vector)
        metadatas.append({"source": file.filename, "chunk_id": i})

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {"message": "File stored successfully", "chunks": len(chunks)}


# ----------------------------
# Query the Vector DB
# ----------------------------
@app.get("/search")
async def search(q: str):
    query_vec = embed(q)

    results = collection.query(
        query_embeddings=[query_vec],
        n_results=3
    )

    return {
        "query": q,
        "matches": results
    }


# ----------------------------
# Root Endpoint
# ----------------------------
@app.get("/")
def root():
    return {"message": "Vector DB FastAPI is running!"}
Running code -

▶️ Run the app
uvicorn main:app --reload
📌 How to use

1️⃣ Upload a document
POST /upload  
Body: form-data  
file: yourfile.txt

2️⃣ Search
GET /search?q=What is a vector database?

🧱 Output Example (search)
{
  "query": "vector database",
  "matches": {
    "ids": [["doc_chunk_0"]],
    "documents": [["Vector databases store embeddings..."]],
    "distances": [[0.12]],
    "metadatas": [[{"source": "doc.txt", "chunk_id": 0}]]
  }
}
