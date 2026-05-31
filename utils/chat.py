# Chat Module for RAG Chatbot
import chromadb
from ollama import embed, chat

print("Loading ChromaDB.....")

chroma_client = chromadb.PersistentClient(
    path="../chroma_db"
)

collection = chroma_client.get_collection(
    name="rag_collection"
)

while True:

    query = input("\nAsk any question (or type exit):\n")

    if query.lower() == "exit":
        break
    query_embedding = embed(
        model="qwen3-embedding:0.6b",
        input=query
    )["embeddings"][0]

    # print("Query Embedding : ", query_embedding)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=4
    )
    context = "\n\n".join(
        results["documents"][0]
    )
    print("Context", context)
    prompt = f"""
You are a document assistant.

Question:
{query}

Retrieved Context:
{context}

Rules:
- Use only the retrieved context.
- If answer is missing, say so.
- Use bullet points.
- Maximum 5 bullet points.
"""

    response = chat(
        model="gemma4:e2b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )
    print("\nAnsweer:\n")
    print(response["message"]["content"])
