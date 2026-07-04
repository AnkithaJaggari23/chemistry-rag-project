from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer

# Connect to Qdrant
client = QdrantClient("localhost", port=6333)

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Create collection (384 dimensions for all-MiniLM-L6-v2)
client.create_collection(
    collection_name="chemistry",
    vectors_config=VectorParams(
        size=384,
        distance=Distance.COSINE
    )
)

print("Collection created")

# Read chemistry file
with open("data/chemistry.txt", "r") as f:
    text = f.read()

# Split into chunks
chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

print(f"Found {len(chunks)} chunks")

# Create embeddings
vectors = model.encode(chunks).tolist()

# Create points
points = [
    PointStruct(
        id=i,
        vector=vectors[i],
        payload={"text": chunks[i]}
    )
    for i in range(len(chunks))
]

# Insert into Qdrant
client.upsert(
    collection_name="chemistry",
    points=points
)

print(f"Inserted {len(points)} chunks into Qdrant")
