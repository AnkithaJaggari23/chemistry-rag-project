from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

# Connect to Qdrant
client = QdrantClient(host="localhost", port=6333)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Question to search
query = "What is the periodic table?"

# Create embedding
query_vector = model.encode(query).tolist()

# Search in Qdrant
results = client.query_points(
    collection_name="chemistry",
    query=query_vector,
    limit=3
)

# Print results
for point in results.points:
    print("\nScore:", point.score)
    print(point.payload["text"])

