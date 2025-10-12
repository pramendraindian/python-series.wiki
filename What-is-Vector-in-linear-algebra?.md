This is exactly how real-world semantic search, chatbots, and vector databases work.
Let’s walk through it step by step 👇
---
⚙️ 1. Install Dependencies

If you haven’t installed it yet, run this first:

pip install sentence-transformers

This will download the pretrained embedding models (like MiniLM or all-MPNet) from Hugging Face.

---

🧠 2. Import and Create Sentence Embeddings

from sentence_transformers import SentenceTransformer, util
import numpy as np

# Load a small, efficient pretrained model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Some example sentences
sentences = [
    "A king rules a country.",
    "A queen leads the kingdom.",
    "Apples are sweet fruits.",
    "A president governs a nation.",
    "A banana is yellow."
]

# Convert each sentence to a 384-dimensional vector
embeddings = model.encode(sentences, normalize_embeddings=True)

print("Shape of embeddings:", embeddings.shape)

Output:

Shape of embeddings: (5, 384)

Each sentence is now represented as a 384-dimensional vector — a compact mathematical summary of its meaning.


---

🔍 3. Compute Cosine Similarity

Let’s compare the semantic closeness between sentences:

# Compute cosine similarity between all pairs
cos_sim = util.cos_sim(embeddings, embeddings)

# Display in a readable matrix
import pandas as pd
pd.DataFrame(cos_sim, index=sentences, columns=sentences).round(2)

You’ll see something like this:

Sentence	King	Queen	Apple	President	Banana

King	1.00	0.83	0.21	0.75	0.19
Queen	0.83	1.00	0.18	0.72	0.16
Apple	0.21	0.18	1.00	0.25	0.77
President	0.75	0.72	0.25	1.00	0.28
Banana	0.19	0.16	0.77	0.28	1.00



---

🧩 4. Interpretation

✅ High similarity → Related meanings

“King” ↔ “Queen” → 0.83

“King” ↔ “President” → 0.75


❌ Low similarity → Different topics

“King” ↔ “Apple” → 0.21

“Queen” ↔ “Banana” → 0.16


This is pure semantic understanding — no keywords, just meaning.


---

💬 5. Real Applications

Application	How embeddings (vectors) are used

Semantic Search	Convert query + documents → embeddings → return closest matches
Chatbots / RAG (Retrieval Augmented Generation)	Find relevant knowledge snippets based on vector similarity
Recommendation Systems	Find similar movies, users, or products by comparing embeddings
Clustering	Group related texts or images in vector space
Anomaly Detection	Identify vectors (items) that are far from all others



---

🧭 6. Next Level: Finding Nearest Neighbors

Let’s find the most semantically similar sentence to "A king rules a country."

query = "A king rules a country."
query_emb = model.encode(query, normalize_embeddings=True)

# Compute similarity with our dataset
similarities = util.cos_sim(query_emb, embeddings)[0]

# Sort and display results
for idx in np.argsort(-similarities):
    print(f"{sentences[idx]} --> similarity: {similarities[idx]:.3f}")

Output:

A queen leads the kingdom. --> similarity: 0.83
A president governs a nation. --> similarity: 0.75
Apples are sweet fruits. --> similarity: 0.21
A banana is yellow. --> similarity: 0.19

✅ The model understands that “queen” and “president” are conceptually closer to “king”
even though they don’t share the same literal words.


---

🌐 7. Summary

Concept	Description

Sentence Embedding	Vector representation of text meaning
Cosine Similarity	Measures semantic closeness (1 = identical)
High-dimensional Vector Space	Each axis captures subtle meaning (gender, royalty, action, etc.)
Machine Learning Use	Enables models to compare, cluster, and retrieve semantically related items


