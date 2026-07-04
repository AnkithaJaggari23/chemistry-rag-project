from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer
import requests

# Connect to Qdrant
client = QdrantClient(host="localhost", port=6333)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

while True:
    question = input("\nAsk a chemistry question: ")

    if question.lower() == "exit":
        break

    # Create query embedding
    query_vector = model.encode(question).tolist()

    # Search Qdrant
    results = client.query_points(
        collection_name="chemistry",
        query=query_vector,
        limit=3
    )

    # Build context
    context = "\n".join(
        [point.payload["text"] for point in results.points]
    )

    print("\nRetrieved Context:")
    print(context)

    prompt = f"""
Answer the question using only the context below.

Context:
{context}

Question:
{question}

Answer:
"""

    # Send to TinyLlama
    response = requests.post(
        "http://localhost:8081/v1/chat/completions",
        json={
            "model": "llama",
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        }
    )

    answer = response.json()["choices"][0]["message"]["content"]

    print("\nAI Answer:")
    print(answer)
