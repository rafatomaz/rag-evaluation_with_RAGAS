import os
from pathlib import Path
import pandas as pd
from datasets import Dataset

from ragas import evaluate
from ragas.llms import OpenAI
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_recall,
    context_precision,
)

from rag_pipeline import SimpleRAG

DATA_PATH = Path("data/qa_eval.csv")


def build_dataset_with_rag(rag: SimpleRAG) -> Dataset:
    df = pd.read_csv(DATA_PATH)

    generated_answers = []
    retrieved_contexts = []

    for _, row in df.iterrows():
        q = row["question"]
        result = rag.answer(q)
        generated_answers.append(result["answer"])
        retrieved_contexts.append(result["contexts"])

    eval_df = pd.DataFrame(
        {
            "question": df["question"],
            "answer": generated_answers,
            "contexts": retrieved_contexts,
            "ground_truth": df["ground_truth"],
        }
    )

    return Dataset.from_pandas(eval_df)


def main():
    rag = SimpleRAG()
    ds = build_dataset_with_rag(rag)

    llm = OpenAI(
        model="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY")
    )

    metrics = [
        answer_relevancy.with_llm(llm),
        faithfulness.with_llm(llm),
        context_precision.with_llm(llm),
        context_recall.with_llm(llm),
    ]

    result = evaluate(ds, metrics=metrics, llm=llm)

    # print(result)
    df = result.to_pandas()
    print("Média das métricas:")
    print(df[["answer_relevancy", "faithfulness",
          "context_precision", "context_recall"]].mean())


if __name__ == "__main__":
    main()
