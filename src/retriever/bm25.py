
# import json
# import re

# from pathlib import Path
# import sys
# from rank_bm25 import BM25Okapi
# from turkish_tokenizer import TurkishTokenizer

# ROOT = Path(__file__).resolve().parents[2]
# sys.path.insert(0, str(ROOT))

# from src.config import CHUNK_DIR

# tokenizer = TurkishTokenizer()

# def tokenize(text):

#     tokens = tokenizer.tokenize(text)

#     tokens = [
#         token
#         for token in tokens
#         if token.strip() and not token.startswith("<")
#     ]

#     return tokens


# class BM25Retriever:

#     def __init__(self, chunk_dir=CHUNK_DIR, k1=1.5, b=0.75):

#         self.chunk_dir = Path(chunk_dir)

#         self.documents = []
#         self.tokenized_corpus = []

#         self.k1 = k1
#         self.b = b

#         self.load_documents()

#         self.bm25 = BM25Okapi(
#             self.tokenized_corpus,
#             k1=self.k1,
#             b=self.b
#         )

#     def load_documents(self):

#         json_files = sorted(self.chunk_dir.glob("*.json"))

#         if not json_files:
#             raise FileNotFoundError(
#                 f"JSON dosyasi bulunamadi: {self.chunk_dir}"
#             )

#         for file_path in json_files:

#             with open(file_path, "r", encoding="utf-8") as file:
#                 data = json.load(file)

#             # JSON list veya tek bir dictionary olabilir.
#             if isinstance(data, dict):
#                 data = data.get("chunks", [data])

#             for item in data:

#                 text = item.get("text", "")
#                 metadata = item.get("metadata", {})

#                 if not text.strip():
#                     continue

#                 document = {
#                     "chunk_id": metadata.get(
#                         "chunk_id",
#                         f"{file_path.stem}_{len(self.documents)}"
#                     ),
#                     "source": metadata.get(
#                         "source",
#                         file_path.stem
#                     ),
#                     "text": text,
#                     "metadata": metadata
#                 }

#                 self.documents.append(document)

#                 tokens = tokenize(text)

#                 self.tokenized_corpus.append(tokens)

#         print(f"Loaded documents: {len(self.documents)}")

#     def search(self, query, top_k=5):

#         query_tokens = tokenize(query)

#         if not query_tokens:
#             return []

#         scores = self.bm25.get_scores(query_tokens)

#         ranked_indices = sorted(
#             range(len(scores)),
#             key=lambda i: scores[i],
#             reverse=True
#         )

#         results = []

#         for rank, index in enumerate(ranked_indices[:top_k], start=1):

#             document = self.documents[index]

#             results.append({
#                 "rank": rank,
#                 "chunk_id": document["chunk_id"],
#                 "source": document["source"],
#                 "score": float(scores[index]),
#                 "text": document["text"],
#                 "metadata": document["metadata"]
#             })

#         return results


# if __name__ == "__main__":

#     retriever = BM25Retriever()

#     query = "Fırat Üniversitesi lisansüstü eğitim başvuru şartları"

#     results = retriever.search(query, top_k=5)

#     print("\nQuery:", query)
#     print("\nBM25 Results:\n")
#     tokens = tokenize(
#         "Fırat Üniversitesi lisansüstü eğitim başvuru şartları"
#     )

#     print(tokens)
#     print(type(tokens))
#     print(type(tokens[0]))

#     for result in results:

#         print(f"Rank: {result['rank']}")
#         print(f"Chunk ID: {result['chunk_id']}")
#         print(f"Source: {result['source']}")
#         print(f"Score: {result['score']:.4f}")
#         # print(f"Text: {result['text'][:300]}")
#         print("-" * 60)


import json
import re

from pathlib import Path
import sys
import pandas as pd

from rank_bm25 import BM25Okapi
from turkish_tokenizer import TurkishTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import CHUNK_DIR, EVAL_FILE, RESULTS_DIR

tokenizer = TurkishTokenizer()

def tokenize(text):

    tokens = tokenizer.tokenize(text)

    tokens = [
        token
        for token in tokens
        if token.strip() and not token.startswith("<")
    ]

    return tokens


class BM25Retriever:

    def __init__(self, chunk_dir=CHUNK_DIR, k1=1.5, b=0.75):

        self.chunk_dir = Path(chunk_dir)

        self.documents = []
        self.tokenized_corpus = []

        self.k1 = k1
        self.b = b

        self.load_documents()

        self.bm25 = BM25Okapi(
            self.tokenized_corpus,
            k1=self.k1,
            b=self.b
        )

    def load_documents(self):

        json_files = sorted(self.chunk_dir.glob("*.json"))

        if not json_files:
            raise FileNotFoundError(
                f"JSON dosyasi bulunamadi: {self.chunk_dir}"
            )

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

                document = {
                    "chunk_id": metadata.get(
                        "chunk_id",
                        f"{file_path.stem}_{len(self.documents)}"
                    ),
                    "source": metadata.get(
                        "source",
                        file_path.stem
                    ),
                    "text": text,
                    "metadata": metadata
                }

                self.documents.append(document)

                tokens = tokenize(text)

                self.tokenized_corpus.append(tokens)

        print(f"Loaded documents: {len(self.documents)}")

    def search(self, query, top_k=5):

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        results = []

        for rank, index in enumerate(ranked_indices[:top_k], start=1):

            document = self.documents[index]

            results.append({
                "rank": rank,
                "chunk_id": document["chunk_id"],
                "source": document["source"],
                "score": float(scores[index]),
                "text": document["text"],
                "metadata": document["metadata"]
            })

        return results



if __name__ == "__main__":

    # 1. BM25 modelini oluştur
    retriever = BM25Retriever()

    # 2. Evaluation Excel dosyasını oku
    df = pd.read_excel(EVAL_FILE)

    TOP_K = 5
    results = []

    # 3. Soruları tek tek işle
    for index, row in df.iterrows():

        question = row["question"]

        if pd.isna(question) or not str(question).strip():
            continue

        question = str(question).strip()

        print(f"\nSoru {index + 1}: {question}")

        # 4. Her soru için yalnızca bir BM25 araması
        retrieved = retriever.search(
            question,
            top_k=TOP_K
        )

        # 5. Chunk ID'lerini ; ile birleştir
        retrieved_ids = ";".join(
            result["chunk_id"]
            for result in retrieved
        )

        print("Retrieved Chunk IDs:", retrieved_ids)

        results.append({
            "question": question,
            "retrieved_chunk_ids": retrieved_ids
        })

    # 6. Sonuçları Excel'e kaydet
    results_df = pd.DataFrame(results)

    output_path = RESULTS_DIR / "bm25_retrieval_results.xlsx"

    with pd.ExcelWriter(output_path) as writer:

        results_df.to_excel(
            writer,
            sheet_name="BM25 Results",
            index=False
        )

    print("\nBM25 retrieval tamamlandı.")
    print(f"Sonuçlar kaydedildi: {output_path}")

