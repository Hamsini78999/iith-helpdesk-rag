"""
Step 3: measure accuracy on REAL student questions.

1. Fill eval_questions.csv (30+ rows). For each question, read the PDF yourself and write
   - expected_keywords: 1-3 words/numbers that MUST appear in a correct answer, separated by ;
     (e.g. "75" for attendance %). Leave EMPTY for questions the documents do NOT cover
     (the correct behaviour there is "not found").
2. python evaluate.py
3. Open results/eval_results.csv, look at each answer, and fix the 'correct' column by hand
   if the automatic keyword check got it wrong. Then run:  python evaluate.py --score-only

The final line gives the numbers for your resume: "Tested on N questions, X% correct".
"""
import argparse
import os
import time

import pandas as pd

OUT = "results/eval_results.csv"


def auto_check(row) -> bool:
    expected = str(row["expected_keywords"]) if pd.notna(row["expected_keywords"]) else ""
    if not expected.strip():                       # out-of-scope question
        return not row["found"]
    ans = str(row["answer"]).lower()
    return row["found"] and all(k.strip().lower() in ans for k in expected.split(";") if k.strip())


def score(df: pd.DataFrame):
    df["correct"] = df["correct"].astype(str).str.lower().isin(["true", "1", "yes"])
    n, acc = len(df), df["correct"].mean() * 100
    oos = df["expected_keywords"].isna() | (df["expected_keywords"].astype(str).str.strip() == "")
    print(f"\nTested on {n} questions -> {acc:.1f}% correct")
    print(f"  in-scope questions:     {(~oos).sum()}  ({df[~oos].correct.mean()*100:.1f}% correct)")
    if oos.any():
        print(f"  out-of-scope questions: {oos.sum()}  ({df[oos].correct.mean()*100:.1f}% correctly said 'not found')")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    if args.score_only:
        return score(pd.read_csv(OUT))

    from rag import answer
    qs = pd.read_csv("eval_questions.csv")
    rows = []
    for i, r in qs.iterrows():
        res = answer(r["question"])
        rows.append({**r.to_dict(), "answer": res["answer"], "found": res["found"],
                     "sources": "; ".join(f"{s['file']} p{s['page']}" for s in res["sources"])})
        print(f"[{i+1}/{len(qs)}] {r['question'][:60]}")
        time.sleep(1)                               # stay inside free-tier rate limits
    df = pd.DataFrame(rows)
    df["correct"] = df.apply(auto_check, axis=1)
    os.makedirs("results", exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"Saved {OUT} - review the 'correct' column by hand!")
    score(df)


if __name__ == "__main__":
    main()
