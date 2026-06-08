"""
rag_search.py
Veloria Tech ML Intern Assignment — Task 3 (Bonus)

Simple RAG-style semantic search:
1. Convert match records into sentences
2. Generate embeddings using sentence-transformers
3. Store embeddings in memory
4. Perform semantic search using cosine similarity
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# 1. Load dataset
# ----------------------------
df = pd.read_csv("match_data.csv")

print(f"Loaded {len(df)} records")

# Normalize column names (IMPORTANT for safety)
df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

# ----------------------------
# 2. Convert rows to text sentences
# ----------------------------
def row_to_text(row):
    return (
        f"{row['team_1']} vs {row['team_2']} at {row['venue']} "
        f"on {row['match_date']}. Result: {row['result']}. "
        f"Top scorer: {row.get('top_scorer', 'N/A')} "
        f"with {row.get('top_score', 'N/A')} runs."
    )

sentences = df.apply(row_to_text, axis=1).tolist()

print("\nSample document:")
print(sentences[0])

# ----------------------------
# 3. Load embedding model
# ----------------------------
print("\nLoading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# ----------------------------
# 4. Create embeddings
# ----------------------------
print("Generating embeddings...")
embeddings = model.encode(sentences)

print(f"Embeddings shape: {embeddings.shape}")

# ----------------------------
# 5. Semantic search function
# ----------------------------
def semantic_search(query, top_k=3):
    """
    Takes a query → returns top-k most similar matches
    using cosine similarity over embeddings.
    """

    query_embedding = model.encode([query])

    scores = cosine_similarity(query_embedding, embeddings)[0]

    top_indices = np.argsort(scores)[::-1][:top_k]

    print("\n==============================")
    print(f"QUERY: {query}")
    print("==============================\n")

    for rank, idx in enumerate(top_indices, 1):
        print(f"[{rank}] {sentences[idx]}")
        print(f"Score: {round(scores[idx], 4)}")
        print("-" * 60)

    return top_indices

# ----------------------------
# 6. Demo queries
# ----------------------------
if __name__ == "__main__":

    demo_queries = [
        "matches where India won",
        "games played in Mumbai",
        "highest scoring match",
        "Australia won matches"
    ]

    print("\n===== DEMO RESULTS =====")

    for q in demo_queries:
        semantic_search(q)

    # ------------------------
    # Interactive mode
    # ------------------------
    print("\nEnter your own queries (type 'exit' to stop):")

    while True:
        user_query = input("\nSearch: ")

        if user_query.lower() in ["exit", "quit", "q"]:
            break

        semantic_search(user_query)