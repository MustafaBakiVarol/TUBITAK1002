
import pandas as pd
import math

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import EVAL_FILE, RESULTS_DIR


# Dosya yolları
BM25_FILE = RESULTS_DIR / "bm25_retrieval_results.xlsx"

TOP_K = 5


def parse_chunk_ids(value):

    if pd.isna(value):
        return []

    return [
        chunk_id.strip()
        for chunk_id in str(value).split(";")
        if chunk_id.strip()
    ]


def calculate_metrics(retrieved_ids, relevant_ids):

    retrieved = retrieved_ids[:TOP_K]
    relevant = set(relevant_ids)

    if not relevant:
        return None

    hits = [
        1 if chunk_id in relevant else 0
        for chunk_id in retrieved
    ]

    # Recall@5
    recall = sum(hits) / len(relevant)

    # Precision@5
    precision = sum(hits) / TOP_K

    # MRR@5
    mrr = 0

    for rank, hit in enumerate(hits, start=1):

        if hit:
            mrr = 1 / rank
            break

    # NDCG@5
    dcg = sum(
        hit / math.log2(rank + 1)
        for rank, hit in enumerate(hits, start=1)
    )

    ideal_hits = min(len(relevant), TOP_K)

    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, ideal_hits + 1)
    )

    ndcg = dcg / idcg if idcg else 0

    return {
        "recall@5": recall,
        "precision@5": precision,
        "mrr@5": mrr,
        "ndcg@5": ndcg
    }


def main():

    # 1. Excel dosyalarını oku
    evaluation_df = pd.read_excel(EVAL_FILE)

    bm25_df = pd.read_excel(BM25_FILE)

    # 2. Soruları eşleştir
    merged_df = pd.merge(
        evaluation_df[["question", "relevant_chunk_id"]],
        bm25_df[["question", "retrieved_chunk_ids"]],
        on="question",
        how="inner"
    )

    results = []

    # 3. Her sorunun sonuçlarını değerlendir
    for index, row in merged_df.iterrows():

        relevant_ids = parse_chunk_ids(
            row["relevant_chunk_id"]
        )

        retrieved_ids = parse_chunk_ids(
            row["retrieved_chunk_ids"]
        )

        metrics = calculate_metrics(
            retrieved_ids,
            relevant_ids
        )

        if metrics is None:
            continue

        print(f"\nQuestion: {row['question']}")
        print("Relevant IDs:", relevant_ids)
        print("Retrieved IDs:", retrieved_ids)
        print("Metrics:", metrics)

        results.append({
            "question": row["question"],
            "relevant_chunk_ids": ";".join(relevant_ids),
            "retrieved_chunk_ids": ";".join(retrieved_ids),
            **metrics
        })

    # 4. Sonuçları DataFrame'e dönüştür
    results_df = pd.DataFrame(results)

    # 5. Genel metrik ortalamalarını hesapla
    metric_columns = [
        "recall@5",
        "precision@5",
        "mrr@5",
        "ndcg@5"
    ]

    summary = results_df[metric_columns].mean()

    print("\n========== BM25 EVALUATION ==========")
    print(summary)

    # 6. Excel dosyasına kaydet
    output_path = RESULTS_DIR / "bm25_evaluation.xlsx"

    with pd.ExcelWriter(output_path) as writer:

        results_df.to_excel(
            writer,
            sheet_name="Question Results",
            index=False
        )

        summary.to_frame(
            name="Mean Score"
        ).to_excel(
            writer,
            sheet_name="Overall Results"
        )

    print(f"\nEvaluation saved: {output_path}")


if __name__ == "__main__":
    main()
