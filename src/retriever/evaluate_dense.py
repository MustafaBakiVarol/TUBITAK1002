import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.config import EVAL_FILE, RESULTS_DIR

DENSE_FILE = Path(RESULTS_DIR) / "dense_retrieval_results.xlsx"
TOP_K = 5


def parse_chunk_ids(value):
    if pd.isna(value):
        return []
    return [c.strip() for c in str(value).split(";") if c.strip()]


def calculate_metrics(retrieved_ids, relevant_ids):
    # Tekrarlanan ID'ler bir kez sayilir.
    retrieved = list(dict.fromkeys(retrieved_ids))[:TOP_K]
    relevant = set(relevant_ids)

    if not relevant:
        return None

    hits = [1 if c in relevant else 0 for c in retrieved]

    mrr = next((1 / rank for rank, hit in enumerate(hits, 1) if hit), 0)
    dcg = sum(hit / math.log2(rank + 1) for rank, hit in enumerate(hits, 1))
    idcg = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, min(len(relevant), TOP_K) + 1)
    )

    return {
        "recall@5": sum(hits) / len(relevant),
        "precision@5": sum(hits) / TOP_K,
        "mrr@5": mrr,
        "ndcg@5": dcg / idcg
    }


def main():
    evaluation_df = pd.read_excel(EVAL_FILE)
    dense_df = pd.read_excel(DENSE_FILE)

    for df in (evaluation_df, dense_df):
        df["question"] = df["question"].astype("string").str.strip()

    merged_df = pd.merge(
        evaluation_df[["question", "relevant_chunk_id"]].dropna(subset=["question"]),
        dense_df[["question", "retrieved_chunk_ids"]].drop_duplicates("question"),
        on="question",
        how="inner"
    )

    results = []

    for _, row in merged_df.iterrows():
        relevant_ids = parse_chunk_ids(row["relevant_chunk_id"])
        retrieved_ids = parse_chunk_ids(row["retrieved_chunk_ids"])
        metrics = calculate_metrics(retrieved_ids, relevant_ids)

        if metrics is None:
            continue

        results.append({
            "question": row["question"],
            "relevant_chunk_ids": ";".join(relevant_ids),
            "retrieved_chunk_ids": ";".join(retrieved_ids),
            **metrics
        })

    if not results:
        raise ValueError("Degerlendirilecek soru yok: sorulari ve ID'leri kontrol edin.")

    results_df = pd.DataFrame(results)
    summary = results_df[["recall@5", "precision@5", "mrr@5", "ndcg@5"]].mean()

    print(f"Degerlendirilen soru: {len(results_df)} / {len(evaluation_df)}")
    print("\n========== DENSE EVALUATION ==========")
    print(summary)

    output_path = Path(RESULTS_DIR) / "dense_evaluation.xlsx"

    with pd.ExcelWriter(output_path) as writer:
        results_df.to_excel(writer, sheet_name="Question Results", index=False)
        summary.to_frame(name="Mean Score").to_excel(writer, sheet_name="Overall Results")

    print(f"\nEvaluation saved: {output_path}")


if __name__ == "__main__":
    main()