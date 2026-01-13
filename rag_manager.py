import pandas as pd
import numpy as np
import faiss
from pathlib import Path
from sentence_transformers import SentenceTransformer

VECTOR_DIR = Path("vector_db")
VECTOR_DIR.mkdir(exist_ok=True)

class RAGManager:
    def __init__(self):
        self.embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        self.vector_db = None
        self.data = None
        self.current_file = None
        self.embeddings = None

    def load_csv(self, file_path: Path):
        self.data = pd.read_csv(file_path)

        if not all(c in self.data.columns for c in ["Date","Quantity_Sold"]):
            raise ValueError("CSV must contain columns: Date, Quantity_Sold")

        self.data = self.data.rename(columns={"Date":"date","Quantity_Sold":"value"})
        self.data = self.data[['date','value']]

        self.data['date'] = pd.to_datetime(self.data['date']).dt.strftime("%Y-%m-%d")
        self.current_file = file_path.name
        return len(self.data)

    def build_embeddings(self):
        if self.data is None:
            return

        texts = self.data["value"].astype(str).tolist()
        self.embeddings = self.embedding_model.encode(texts, normalize_embeddings=True)

        dim = self.embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(self.embeddings.astype("float32"))
        self.vector_db = index

    def query_similar(self, value, k=5):
        if self.vector_db is None:
            return []

        q_emb = self.embedding_model.encode([str(value)], normalize_embeddings=True)
        scores, idxs = self.vector_db.search(q_emb.astype("float32"), k)

        out = []
        for i in idxs[0]:
            row = self.data.iloc[i]
            out.append((row["date"], row["value"]))
        return out

    def answer_question(self, question: str):
        sims = self.query_similar(question, k=5)
        text = "Relevant past values:\n" + "\n".join([f"{d}: {v}" for d, v in sims])
        return text
