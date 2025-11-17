Here’s a clear, practical guide to building Product Recommendations Based on User Search History — one of the most powerful and widely used recommendation strategies (Amazon, Flipkart, YouTube, Myntra all use this technique).


---

🚀 Product Recommendation Based on Search History

Search history–based recommendation means:

👉 “Recommend products similar to what the user has been searching for.”
👉 It is a short-term intent–based system, giving very high conversion rates.


---

🧠 1. How It Works (Concept)

When a user searches for keywords like:

"running shoes"
"wireless earbuds"
"laptop under 50000"

You map those keywords to:

Product categories

Product titles

Descriptions

Tags

Embeddings

Historical search-to-purchase patterns


Then recommend products similar to the user's recent search keywords.


---

🏗️ 2. System Architecture (Text Version Since Image Limit Active)

┌──────────────────────────────────┐
          │           User Searches           │
          │   (keywords, timestamps, freq)    │
          └─────────────────────┬─────────────┘
                                │
                                ▼
                ┌─────────────────────────────┐
                │      Search Log Store        │
                │ (MongoDB / Redis / Postgres) │
                └─────────────────┬────────────┘
                                  │
                                  ▼
              ┌──────────────────────────────────┐
              │      NLP Processing Layer         │
              │ • Tokenization                    │
              │ • TF-IDF / Word2Vec / BERT        │
              │ • Query vectorization             │
              └───────────────┬──────────────────┘
                              │
                              ▼
          ┌───────────────────────────────────────────┐
          │      Product Vector Store (FAISS/VectorDB) │
          │  (Embeddings for all products)             │
          └──────────────────────────┬─────────────────┘
                                     │
                                     ▼
                      ┌──────────────────────────┐
                      │ Nearest Neighbor Search   │
                      │ (Cosine Similarity / ANN) │
                      └──────────────┬───────────┘
                                     │
                                     ▼
                   ┌────────────────────────────────────┐
                   │ Recommendation Engine API (FastAPI) │
                   └──────────────────┬─────────────────┘
                                      │
                                      ▼
                      ┌──────────────────────────────┐
                      │ Frontend Recommendations UI  │
                      └──────────────────────────────┘


---

🧩 3. Python Implementation

✔️ Step 1: Convert product descriptions into vectors

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

products = pd.read_csv("products.csv")

tfidf = TfidfVectorizer(stop_words='english')
product_vectors = tfidf.fit_transform(products["description"])


---

✔️ Step 2: Convert Search Query → Vector

def search_to_vector(query):
    return tfidf.transform([query])


---

✔️ Step 3: Find Similar Products

def recommend_from_search(query, top_n=5):
    query_vec = search_to_vector(query)
    scores = cosine_similarity(query_vec, product_vectors).flatten()
    
    idx = scores.argsort()[::-1][:top_n]
    return products.iloc[idx][["product_id", "title", "price"]]


---

🔍 Example Usage

recommend_from_search("wireless gaming headphones")

Output might be:

Boat Rockerz 550

Logitech G435

Sony WH-CH510

JBL Tune 760

HyperX Cloud Stinger

Nice — here’s a complete, ready-to-run codebase for a product-recommendation system that recommends products based on user search history. It uses:

TF-IDF (fast, simple) for product & query vectors

A weighted search-history → user profile (recency + frequency)

Cosine similarity / optional FAISS for fast nearest-neighbor search

A FastAPI microservice that exposes recommendation endpoints


Assumptions (matches the datasets I previously created for you):

products_10000_realistic.csv — product catalog (has product_id,title,description,category,brand,price,rating,stock,discount,num_reviews,tags)

search_history_50000.csv — search history (has user_id,search_query,timestamp,device,location)


Files included below:

1. requirements.txt


2. recommender.py — building vectors, user profile, search and recommend functions (+ FAISS optional)


3. api.py — FastAPI server exposing endpoints


4. build_index.py — optional script to prebuild and save TF-IDF matrix + FAISS index (recommended for production)


5. Usage instructions



Copy the files into a project folder and run.


---

requirements.txt

fastapi
uvicorn[standard]
pandas
scikit-learn
numpy
python-dateutil
tqdm
faiss-cpu  # optional: remove if you don't want FAISS

> If you don't want FAISS, remove the faiss-cpu line. Installing faiss-cpu on some systems requires special steps — use the TF-IDF-only path if needed.




---

recommender.py

"""
recommender.py

Provides:
- Product vectorization (TF-IDF on title+description+tags)
- User profile building from search history (recency + frequency weighting)
- Recommendation functions (cosine similarity and optional FAISS)
"""

import os
import pickle
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dateutil import parser
from tqdm import tqdm

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

# ---------------------------------------------------------------------
# Config / file paths (adjust as needed)
# ---------------------------------------------------------------------
PRODUCTS_CSV = "products_10000_realistic.csv"
SEARCH_HISTORY_CSV = "search_history_50000.csv"
TFIDF_PICKLE = "tfidf_vectorizer.pkl"
PRODUCT_MATRIX_NPY = "product_vectors.npy"
PRODUCT_INDEX_PICKLE = "product_index.pkl"  # holds product_id -> row mapping
FAISS_INDEX_FILE = "faiss_index.bin"

# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def _text_for_product(row: pd.Series) -> str:
    # Combine fields to create a single text for vectorization
    parts = [
        str(row.get("title", "")),
        str(row.get("description", "")),
        str(row.get("category", "")),
        str(row.get("brand", "")),
        str(row.get("tags", ""))
    ]
    return " ".join([p for p in parts if p and p != "nan"])

# ---------------------------------------------------------------------
# Build product vectors using TF-IDF
# ---------------------------------------------------------------------
def build_product_tfidf(products_csv: str = PRODUCTS_CSV,
                        save_vectorizer: bool = True,
                        save_matrix: bool = True) -> Tuple[TfidfVectorizer, np.ndarray, Dict[int, int]]:
    """
    Reads products CSV, builds TF-IDF vectorizer on combined text,
    and returns (vectorizer, product_matrix (n_products x n_features), product_id_to_row_index)
    """
    print("Loading products from:", products_csv)
    df = pd.read_csv(products_csv)
    df.fillna("", inplace=True)

    # Create text field
    df["__text"] = df.apply(_text_for_product, axis=1)

    print("Fitting TF-IDF vectorizer on product text...")
    tfidf = TfidfVectorizer(stop_words="english", max_features=20000)
    product_matrix = tfidf.fit_transform(df["__text"]).astype(np.float32)  # sparse matrix

    # Map product_id -> row index
    product_id_to_idx = {int(pid): idx for idx, pid in enumerate(df["product_id"].astype(int).tolist())}

    if save_vectorizer:
        with open(TFIDF_PICKLE, "wb") as f:
            pickle.dump({"vectorizer": tfidf, "products_df": df.reset_index(drop=True)}, f)
        print("Saved TF-IDF vectorizer and product dataframe to:", TFIDF_PICKLE)

    if save_matrix:
        # Save dense array? We'll store sparse as np.float32 arrays by converting to dense if small,
        # but for 10k x 20k dense may be large. We'll save CSR via scipy if needed.
        # For simplicity, save sparse via pickle
        with open(PRODUCT_MATRIX_NPY, "wb") as f:
            pickle.dump(product_matrix, f)
        with open(PRODUCT_INDEX_PICKLE, "wb") as f:
            pickle.dump(product_id_to_idx, f)
        print("Saved product matrix and index mapping.")

    return tfidf, product_matrix, product_id_to_idx

# ---------------------------------------------------------------------
# Load product matrix & vectorizer
# ---------------------------------------------------------------------
def load_products_data():
    with open(TFIDF_PICKLE, "rb") as f:
        obj = pickle.load(f)
    tfidf = obj["vectorizer"]
    products_df = obj["products_df"]

    with open(PRODUCT_MATRIX_NPY, "rb") as f:
        product_matrix = pickle.load(f)

    with open(PRODUCT_INDEX_PICKLE, "rb") as f:
        product_id_to_idx = pickle.load(f)

    return tfidf, product_matrix, product_id_to_idx, products_df

# ---------------------------------------------------------------------
# Build user profile from search history
# ---------------------------------------------------------------------
def _decay_weight(days_old: float, half_life_days: float = 14.0) -> float:
    # exponential decay: weight = 0.5^(days / half_life)
    return 0.5 ** (days_old / half_life_days)

def build_user_profile(user_id: int,
                       tfidf: TfidfVectorizer,
                       search_history_csv: str = SEARCH_HISTORY_CSV,
                       now=None,
                       recent_days_threshold: int = 120) -> Optional[np.ndarray]:
    """
    Build a user profile vector from the user's search history.
    Strategy:
      - Load user's searches
      - For each search: transform with tfidf.transform(query)
      - Weight each search vector by recency (and optionally frequency)
      - Sum (or average) -> normalized user vector
    """
    if now is None:
        from datetime import datetime
        now = datetime.now()

    df = pd.read_csv(search_history_csv)
    df["timestamp"] = df["timestamp"].apply(lambda x: parser.parse(x) if not pd.isna(x) else None)
    user_df = df[df["user_id"] == int(user_id)].copy()
    if user_df.empty:
        return None

    vectors = []
    weights = []
    for _, row in user_df.iterrows():
        ts = row["timestamp"]
        if ts is None:
            continue
        days_old = (now - ts).total_seconds() / (3600 * 24)
        if days_old > recent_days_threshold:
            continue
        w = _decay_weight(days_old)
        q = str(row["search_query"])
        vec = tfidf.transform([q]).toarray().astype(np.float32)[0]
        vectors.append(vec * w)
        weights.append(w)

    if not vectors:
        return None

    user_vec = np.sum(vectors, axis=0)
    # normalize
    norm = np.linalg.norm(user_vec)
    if norm > 0:
        user_vec = user_vec / norm
    return user_vec.reshape(1, -1)

# ---------------------------------------------------------------------
# Recommendation functions
# ---------------------------------------------------------------------
def recommend_for_user(user_id: int,
                       top_n: int = 10,
                       tfidf: Optional[TfidfVectorizer] = None,
                       product_matrix=None,
                       product_id_to_idx: Dict[int, int] = None,
                       products_df: pd.DataFrame = None,
                       use_faiss: bool = False) -> List[Tuple[int, float]]:
    """
    Return list of (product_id, score) for the user
    """
    if tfidf is None or product_matrix is None or product_id_to_idx is None or products_df is None:
        tfidf, product_matrix, product_id_to_idx, products_df = load_products_data()

    user_vec = build_user_profile(user_id, tfidf)
    if user_vec is None:
        return []

    if use_faiss and HAS_FAISS:
        # assume product_matrix is sparse; convert appropriately
        # Convert product_matrix to dense float32 matrix if it's small enough, else build faiss on the fly in build_index.py
        # Here we attempt to convert to dense. If OOM, instruct user to build faiss index separately.
        try:
            if hasattr(product_matrix, "toarray"):
                prod_dense = product_matrix.toarray().astype(np.float32)
            else:
                prod_dense = np.asarray(product_matrix).astype(np.float32)
        except MemoryError:
            raise MemoryError("Cannot convert product matrix to dense memory; prebuild a FAISS index using build_index.py")

        # build faiss index on the fly (for demonstration). For production, build_index.py should be used.
        dim = prod_dense.shape[1]
        index = faiss.IndexFlatIP(dim)  # inner product for cosine if vectors are normalized
        faiss.normalize_L2(prod_dense)
        index.add(prod_dense)
        q = user_vec.astype(np.float32)
        faiss.normalize_L2(q)
        D, I = index.search(q, top_n)
        results = []
        for score, idx in zip(D[0], I[0]):
            pid = int(products_df.iloc[idx]["product_id"])
            results.append((pid, float(score)))
        return results

    # TF-IDF + cosine similarity path
    # If product_matrix is sparse, use sklearn cosine_similarity which can take sparse x dense
    # product_matrix: sparse matrix (n_products x n_feats)
    # user_vec: dense (1 x n_feats)
    sims = cosine_similarity(user_vec, product_matrix).flatten()  # length n_products
    top_idx = np.argsort(sims)[::-1][:top_n]
    out = []
    for idx in top_idx:
        pid = int(products_df.iloc[idx]["product_id"])
        out.append((pid, float(sims[idx])))
    return out

# ---------------------------------------------------------------------
# Helper: get product details by ids
# ---------------------------------------------------------------------
def get_products_by_ids(product_ids: List[int], products_df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    if products_df is None:
        _, _, _, products_df = load_products_data()
    return products_df[products_df["product_id"].isin(product_ids)].copy()

# ---------------------------------------------------------------------
# CLI test
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("Building TF-IDF and product vectors (if not already built)...")
    if not (os.path.exists(TFIDF_PICKLE) and os.path.exists(PRODUCT_MATRIX_NPY) and os.path.exists(PRODUCT_INDEX_PICKLE)):
        build_product_tfidf()
    print("Done. You can now import recommender and call recommend_for_user().")


---

build_index.py (optional — builds normalized dense matrix + FAISS index for production)

"""
build_index.py

Prebuilds a FAISS index for faster recommendations at runtime.
This script will:
- Load TF-IDF vectorizer and sparse product_matrix
- Convert to dense (be careful with memory), normalize vectors
- Build and save FAISS IndexFlatIP index to disk
"""

import pickle
import numpy as np
import faiss
from recommender import PRODUCT_MATRIX_NPY, TFIDF_PICKLE, PRODUCT_INDEX_PICKLE, FAISS_INDEX_FILE

def build_faiss():
    print("Loading product matrix and TF-IDF...")
    with open(TFIDF_PICKLE, "rb") as f:
        obj = pickle.load(f)
    products_df = obj["products_df"]

    with open(PRODUCT_MATRIX_NPY, "rb") as f:
        product_matrix = pickle.load(f)

    print("Converting product matrix to dense array (may need a lot of RAM)...")
    if hasattr(product_matrix, "toarray"):
        prod_dense = product_matrix.toarray().astype(np.float32)
    else:
        prod_dense = product_matrix.astype(np.float32)

    print("Normalizing product vectors for cosine (L2)...")
    faiss.normalize_L2(prod_dense)

    dim = prod_dense.shape[1]
    index = faiss.IndexFlatIP(dim)
    print("Adding vectors to FAISS index...")
    index.add(prod_dense)

    print("Saving FAISS index to disk:", FAISS_INDEX_FILE)
    faiss.write_index(index, FAISS_INDEX_FILE)
    print("Done.")

if __name__ == "__main__":
    build_faiss()


---

api.py (FastAPI service)

"""
api.py

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
- GET /recommend/user/{user_id}?top_n=10
  returns top products for a user based on search history
- GET /product/{product_id}
  product metadata
- POST /rebuild (admin) - to rebuild TF-IDF (optional)
"""

import pickle
from fastapi import FastAPI, HTTPException, Query
from typing import List
import uvicorn

from recommender import load_products_data, recommend_for_user, PRODUCT_MATRIX_NPY, TFIDF_PICKLE

app = FastAPI(title="Search-History Based Recommender")

# Load models on startup
print("Loading data & TF-IDF vectorizer...")
tfidf, product_matrix, product_id_to_idx, products_df = load_products_data()
print("Loaded.")

@app.get("/recommend/user/{user_id}")
def recommend_user(user_id: int, top_n: int = Query(10, ge=1, le=100), use_faiss: bool = False):
    """
    Recommend top_n products for the user_id using their search history.
    """
    results = recommend_for_user(user_id=user_id,
                                 top_n=top_n,
                                 tfidf=tfidf,
                                 product_matrix=product_matrix,
                                 product_id_to_idx=product_id_to_idx,
                                 products_df=products_df,
                                 use_faiss=use_faiss)
    if not results:
        raise HTTPException(status_code=404, detail="No search history found for user or no matches")

    # Prepare full product details
    product_ids = [r[0] for r in results]
    products = products_df[products_df["product_id"].isin(product_ids)]
    # preserve order
    products = products.set_index("product_id").loc[product_ids].reset_index()

    resp = []
    for pid, score in results:
        row = products[products["product_id"] == pid].iloc[0].to_dict()
        row["score"] = score
        resp.append(row)
    return {"user_id": user_id, "recommendations": resp}

@app.get("/product/{product_id}")
def product_detail(product_id: int):
    row = products_df[products_df["product_id"] == product_id]
    if row.empty:
        raise HTTPException(status_code=404, detail="Product not found")
    return row.iloc[0].to_dict()

@app.post("/rebuild")
def rebuild():
    """
    Unsafe admin endpoint to rebuild TF-IDF from CSV.
    Use in development only.
    """
    import recommender
    recommender.build_product_tfidf(save_vectorizer=True, save_matrix=True)
    return {"status": "rebuild_started"}

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)


---

How it works — short summary

1. recommender.build_product_tfidf() extracts combined textual features from product catalog and fits a TF-IDF vectorizer, saving vectorizer + product matrix.


2. build_user_profile() turns a user's recent search queries into vectors, weighting by recency using exponential decay.


3. recommend_for_user() computes cosine similarity between user profile and all product vectors and returns top-N products. Optionally you can use FAISS for faster ANN search.


4. api.py exposes an HTTP endpoint /recommend/user/{user_id} that returns product metadata + score.




---

Run locally (quick start)

1. Create a virtualenv and install packages:

python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

If faiss-cpu fails, remove it from requirements.txt and install later following FAISS docs.


2. Ensure the CSV files are in the same folder:

products_10000_realistic.csv

search_history_50000.csv



3. Build TF-IDF and product vectors (first time):

python -c "from recommender import build_product_tfidf; build_product_tfidf()"

This will create tfidf_vectorizer.pkl and product_vectors.npy and mapping.


4. (Optional) Build FAISS index for faster searches:

python build_index.py


5. Run the API:

uvicorn api:app --reload --host 0.0.0.0 --port 8000


6. Test:

GET http://localhost:8000/recommend/user/42?top_n=10

GET http://localhost:8000/product/101





---

Production tips & improvements

Replace TF-IDF with semantic embeddings (Sentence Transformers) for much better semantic matches. (Requires downloading model weights.)

Store product vectors in a vector DB (FAISS / Pinecone / Milvus) for scaling to millions of items.

Add business rules: filter out-of-stock products, boost sponsored products, apply price range filters, personalize by user segments.

Cache user profiles and results in Redis; update incrementally when new searches occur.

Add A/B testing and online metrics (CTR, conversion) to evaluate models.

Secure the /rebuild endpoint and add authentication.



---

If you want, I can (pick one):

convert the TF-IDF approach to Sentence Transformers + code to generate embeddings, or

produce a Dockerfile + docker-compose.yml to run the service, or

generate a sample transactions.csv and an item-based collaborative filtering module.


Which one should I create next?

---

🧠 4. Improving With Search History Weighting

Weight searches based on:

Recency

Frequency

Time spent on product

Click-through

Price sensitivity

Cart/add-to-wishlist actions


Weighted Search Vector

import numpy as np

def recommend_from_search_history(searches, weights):
    vectors = [search_to_vector(q).toarray()[0] * w for q, w in zip(searches, weights)]
    final_query_vector = np.sum(vectors, axis=0).reshape(1, -1)
    
    scores = cosine_similarity(final_query_vector, product_vectors).flatten()
    idx = scores.argsort()[::-1][:10]
    
    return products.iloc[idx][["product_id", "title", "price"]]


---

🛠️ 5. Production Enhancements

🔵 Use Embeddings (BERT/Sentence Transformers)

Better than TF-IDF for semantic search:

“iPhone charger”
→ Maps to “Lightning cable”

🔵 Use FAISS for fast recommendations

Handles millions of products.

🔵 Use Redis Search for caching and fast lookups

Highly scalable for e-commerce.


---

🧪 6. Real Examples

User Search History:

["running shoes", "sports footwear", "nike men shoes"]

Recommendations:

Nike Revolution 6

Adidas RunFalcon

Puma Hybrid NX

Adidas Lite Racer

Skechers GoRun



---

📦 7. Next Steps You Can Ask For

I can generate:

✅ Full architecture (PNG) once your limit resets
✅ Project folder structure
✅ FastAPI microservice for recommendation
✅ Code using BERT embeddings + FAISS (Industry standard)
✅ Search history analytics dashboard
✅ Docker + CI/CD pipeline

