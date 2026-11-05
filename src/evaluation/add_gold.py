"""
Add extra acceptable gold documents to a question in data/eval/testset_draft.csv.
Only add a document if its retrieved text really contains the answer.

Usage (close Excel first):
    python src/evaluation/add_gold.py B003 20150001240 20210023739
    python src/evaluation/add_gold.py S001 SP-2009-566-ADD 20260001140
Then run:  python src/evaluation/finalize_testset.py
"""
import sys

import pandas as pd

PATH = "data/eval/testset_draft.csv"

if len(sys.argv) < 3:
    sys.exit(__doc__)
qid, new_docs = sys.argv[1], sys.argv[2:]
df = pd.read_csv(PATH, encoding="utf-8-sig", dtype=str).fillna("")
mask = df["id"] == qid
if not mask.any():
    sys.exit(f"No row with id {qid} in {PATH}. Draft ids look like S001 (single fact), B001 (broad), O001 (out of scope).")
i = df.index[mask][0]
have = [g.strip() for g in df.at[i, "gold_doc_id"].split(";") if g.strip()]
added = [d for d in new_docs if d not in have]
df.at[i, "gold_doc_id"] = ";".join(have + added)
if added:
    df.at[i, "notes"] = (df.at[i, "notes"] + " | " if df.at[i, "notes"] else "") + "gold added after retrieval review: " + ";".join(added)
df.to_csv(PATH, index=False, encoding="utf-8-sig")
print(f"{qid}: gold_doc_id is now {df.at[i, 'gold_doc_id']}")