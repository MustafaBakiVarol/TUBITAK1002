import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import CHUNK_DIR, EVAL_FILE, RESULTS_DIR

MODEL_NAME = "intfloat/multilingual-e5-base"
TOP_K = 5


class DenseRetriever:

    def __init__(self, chunk_dir=CHUNK_DIR, model_name=MODEL_NAME, batch_size=32):
        self.chunk_dir = Path(chunk_dir)
        self.model_name = model_name
        self.batch_size = batch_size
        self.documents = []

        self.load_documents()
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.load_or_create_embeddings()

    def load_documents(self):
        json_files = sorted(self.chunk_dir.glob("*.json"))
        if not json_files:
            raise FileNotFoundError(f"JSON dosyasi bulunamadi: {self.chunk_dir}")

        for file_path in json_files:
            with open(file_path, "r", encoding="utf-8") as file:
                data = json.load(file)

            # JSON list veya tek bir dictionary olabilir.
            if isinstance(data, dict):
                data = data.get("chunks", [data])

            for item in data:
                text = item.get("text", "")
                metadata = item.get("metadata", {})

                if not text.strip():
                    continue

                self.documents.append({
                    "chunk_id": str(metadata.get(
                        "chunk_id", f"{file_path.stem}_{len(self.documents)}"
                    )),
                    "source": metadata.get("source", file_path.stem),
                    "text": text,
                    "metadata": metadata
                })

        print(f"Loaded documents: {len(self.documents)}")

    def encode(self, texts, prefix):
        # E5 modelleri "query: " ve "passage: " on ekleri bekler.
        if "e5" in self.model_name.lower():
            texts = [prefix + text for text in texts]

        # Normalize vektorlerde ic carpim = kosinus benzerligi
        return self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 1
        )

    def load_or_create_embeddings(self):
        texts = [document["text"] for document in self.documents]

        # Model veya metinler degisirse onbellek adi da degisir.
        key = json.dumps([self.model_name, texts], ensure_ascii=False)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        cache_path = Path(RESULTS_DIR) / f"dense_embeddings_{digest}.npy"

        if cache_path.exists():
            print(f"Embedding onbellekten okundu: {cache_path}")
            return np.load(cache_path)

        embeddings = self.encode(texts, "passage: ")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, embeddings)
        return embeddings

    def search(self, query, top_k=TOP_K):
        if not query.strip():
            return []

        query_embedding = self.encode([query], "query: ")[0]
        scores = self.embeddings @ query_embedding
        ranked_indices = np.argsort(-scores, kind="stable")[:top_k]

        return [
            {**self.documents[i], "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(ranked_indices, start=1)
        ]


if __name__ == "__main__":
    retriever = DenseRetriever()
    df = pd.read_excel(EVAL_FILE)
    results = []

    for index, row in df.iterrows():
        question = row["question"]

        if pd.isna(question) or not str(question).strip():
            continue

        question = str(question).strip()
        print(f"\nSoru {index + 1}: {question}")

        retrieved_ids = ";".join(
            result["chunk_id"] for result in retriever.search(question)
        )
        print("Retrieved Chunk IDs:", retrieved_ids)

        results.append({
            "question": question,
            "retrieved_chunk_ids": retrieved_ids
        })

    Path(RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    output_path = Path(RESULTS_DIR) / "dense_retrieval_results.xlsx"

    pd.DataFrame(results).to_excel(
        output_path, sheet_name="Dense Results", index=False
    )

    print(f"\nDense retrieval tamamlandi: {output_path}")