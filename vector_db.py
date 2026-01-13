import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from pathlib import Path
import numpy as np
import pickle

class VectorDB:
    def __init__(self, db_dir="vector_db"):
        self.db_dir = Path(db_dir)
        self.db_dir.mkdir(exist_ok=True)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")
        self.index_path = self.db_dir / "index.faiss"
        self.meta_path = self.db_dir / "meta.pkl"
        self.index = None
        self.meta = []
        self.load_index()

    def load_index(self):
        """
        Load existing FAISS index and metadata if they exist.
        """
        if self.index_path.exists() and self.meta_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            with open(self.meta_path, "rb") as f:
                self.meta = pickle.load(f)
        else:
            self.index = None
            self.meta = []

    def add_csv(self, file_path):
        """
        Add CSV data to the vector database.
        Each row is converted to a string and embedded.
        """
        df = pd.read_csv(file_path)

        texts = df.astype(str).agg(" | ".join, axis=1).tolist()

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        if self.index is None:
            self.index = faiss.IndexFlatIP(embeddings.shape[1])

        self.index.add(embeddings)

        self.meta.extend(texts)

        faiss.write_index(self.index, str(self.index_path))
        with open(self.meta_path, "wb") as f:
            pickle.dump(self.meta, f)

    def search(self, query, top_k=5):
        """
        Search the vector DB for top_k similar rows for a query string.
        Returns list of (text, score)
        """
        if self.index is None or len(self.meta) == 0:
            return []

        q_vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        scores, indices = self.index.search(q_vec, top_k)
        results = [(self.meta[i], float(scores[0][idx])) for idx, i in enumerate(indices[0])]
        return results
