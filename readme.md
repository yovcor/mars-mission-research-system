# Mars Mission Research Assistant

Ask a question about human missions to Mars and get an answer grounded in NASA technical reports, with the report and page number behind every claim. If the reports don't cover the question, it says so instead of guessing.

I'm curious about space, and about what it would actually take for people to live on Mars. Nobody can read hundreds of NASA reports for every question, so I built a system that does the reading, and then I tested how far it can be trusted.

> **Screenshot:** add `docs/screenshot.png` of the Streamlit app here.

**Example** *(paste a real answer from your app here)*
> **Q:** What are the dimensions and control mass of the Common Habitat concept?
> **A:** ... [1]
> **Source:** [1] *title of the report*, p. xx

## How it works

```mermaid
flowchart LR
  A["166 NASA NTRS reports (PDF)"] --> B["PyMuPDF text extraction<br/>headers removed, page numbers kept"]
  B --> C["Chunking: ~400 tokens, 60 overlap<br/>7,563 chunks"]
  C --> D["bge-small embeddings"] --> E[("Chroma")]
  C --> F["BM25 keyword index"]
  Q["Question"] --> G["Dense search, top 50"]
  Q --> H["BM25 search, top 50"]
  E --> G
  F --> H
  G --> I["Reciprocal Rank Fusion"]
  H --> I
  I --> J["MiniLM cross-encoder re-rank<br/>top 20 to best 4"]
  G --> K{"Top dense similarity >= 0.70?"}
  K -- no --> R["Decline without calling the LLM"]
  K -- yes --> L["Llama 3.1 8B via Ollama<br/>answer only from the passages, cite [n]"]
  J --> L
  L --> M["Answer with report title and page, or a decline"]
```

- **Extraction and chunking:** text is pulled page by page so every chunk keeps its report ID and page range. Headers, footers, chart ticks and OCR debris are filtered out. Short headings stay attached to the paragraph under them.
- **Hybrid retrieval:** vector search finds passages that mean the same thing; BM25 finds exact terms like "NTR" or "Sabatier". Reciprocal Rank Fusion merges the two lists.
- **Re-ranking:** a small cross-encoder re-scores the top 20 candidates and the best 4 go to the LLM.
- **Refusal in two layers:** a similarity gate before generation, and a prompt that tells the model to decline when the passages don't contain the answer.
- **Everything runs locally and for free:** CPU laptop, Ollama, no API key needed.

## The data

166 NASA Technical Reports Server documents (about 4,800 pages) on eight topics: radiation, life support, entry/descent/landing, propulsion, in-situ resource utilization, human health, mission architecture, and surface systems. They include the Mars Design Reference Architecture 5.0 and its addendum. The PDFs are not in this repo. `data/sources.csv` lists every report (ID, title, year, topic, URL).

Cleaning I did before indexing: dropped scanned PDFs, one-page abstracts and posters, duplicate versions of the same report, and one compilation of unrelated fellowship reports.

## How I tested it

I wrote a test set of 61 questions before tuning anything:

| Type | Count | Notes |
|---|---|---|
| Single-fact | 41 | Drafted by a local LLM from random chunks, then rewritten or removed by hand (18 of 59 drafts dropped) |
| Broad / multi-source | 8 | Written by hand, several valid source documents each |
| Out-of-scope | 12 | Unrelated, false-premise, and near-miss questions |

Each answerable question has a reference answer and gold source documents and pages. 20% of each type is held out as a `test` split I only looked at once; the rest (`dev`, 49 questions: 39 answerable, 10 out-of-scope) is what I tuned against.

*(Say here how you built it. If an AI assistant helped review the drafts and write reference answers, say so, for example: "reviewed with help from an AI assistant and spot-checked by me.")*

### Retrieval (dev, 39 answerable questions)

| Retriever | Right doc in top 1 | top 3 | top 5 | Right pages in top 5 | MRR | Median latency |
|---|---|---|---|---|---|---|
| Dense only (bge-small) | 77% | 82% | 85% | 79% | 0.81 | 0.08 s |
| + BM25 hybrid | 77% | 85% | **97%** | **94%** | 0.83 | 0.17 s |
| + MiniLM re-ranker | **85%** | **92%** | 95% | **94%** | **0.90** | 1.6 s |

Hybrid search is the big win (+12 points at top 5). The re-ranker mostly sharpens the top of the list. A larger re-ranker (`bge-reranker-base`) took about 22 s per query on my CPU and gave no top-5 gain in my first comparison, so I switched to MiniLM.

### Answers (dev, Llama 3.1 8B, 4 passages per question, no gate)

| | Hybrid | Hybrid + re-rank |
|---|---|---|
| Out-of-scope questions declined | 10/10 | 10/10 |
| Answerable questions wrongly declined | 3/39 (7.7%) | 2/39 (5.1%) |
| Cited passage comes from a gold document | 84% | 89% |
| Gold document was among the 4 passages shown | 87% | 95% |
| Citations pointing at a passage that doesn't exist | 2.8% | 0% |

With a local 8B model as judge on the re-ranked run: mean correctness 1.46 out of 2 (54% fully correct, 92% at least partly correct), faithfulness 0.97, and 13% of answers contained at least one unsupported claim. **Caveat:** the judge is the same model that wrote the answers, so it leans generous. Agreement with my own manual grading on 15 answers: *[fill in after you run `--agreement`]*.

*(Your existing text starts here. Rename "Phase 8: Refusal calibration" to "How it refuses" and keep it as it is, including the held-out test result.)*

## Examples

**Worked** *(pick 3 from `data/eval/results/answers_rerank_llama.txt`; the judge scored these fully correct and fully faithful: Q028, Q037, Q050, Q057, Q058)*

> Question, answer, and the cited report and page for each, plus one line on why it worked.

**Failed or struggled** *(pick 3)*
- **Broad question on dense retrieval alone:** "Why is sending humans to Mars so difficult?" Dense search returned passages with similarity only 0.72 to 0.74, and two of five were public-outreach sections, not technical challenges. The answer padded a thin result with speculation. *[Re-run it with the final pipeline and paste the new answer.]*
- **Wrongly declined:** Q033 ("keep out zones" in the V2Suit concept) was declined in both configurations, and Q021 (NTR specific impulse) only after re-ranking. *[Open the CONTEXT DOCS line for each in `answers_rerank_llama.txt` and write what went wrong: right passage missing, or model overcautious.]*
- **Near-miss questions:** "Current status of SpaceX Starship test flights?" scored 0.754 similarity because one report discusses Starship as a lander. The gate can't catch it; the LLM's refusal does.

## What I learned

- **Gold labels lie when facts repeat.** The same figure appears in several reports, so my first scores undercounted correct retrieval. I read the misses and added valid documents.
- **Don't use re-ranker scores for refusal.** The re-ranker scored "How much does a SpaceX Raptor engine cost?" at 1.000 because the retrieved passage was on topic. The dense similarity was the better out-of-scope signal.
- **Check the judge.** My first LLM-judge run scored almost everything 0, because the model copied the example values in my prompt. I fixed the prompt and now report how well the judge agrees with my manual grades.
- **Display is not data.** Words looked glued together in my terminal, but the text was fine. I checked with counts before changing the extractor.

## Limitations

- The test set is small: 39 answerable dev questions, so one question moves a score by 2.6 points. Treat gaps under about 5 points as noise.
- The held-out split has only 2 out-of-scope questions, so the refusal results are preliminary.
- Charts, figures and most tables are not indexed, so facts that only live in a table won't be found. Older scanned reports have OCR errors.
- On a CPU laptop each answer takes about 80 seconds.
- The corpus is a snapshot of selected NASA reports, not everything ever written about Mars.

## Run it yourself

```powershell
pip install -r requirements.txt
ollama pull llama3.1:8b
python src/ingestion/fetch_from_sources.py
python src/ingestion/extract_text.py
python src/ingestion/chunk_pages.py --target-tokens 400 --overlap 60
python src/retrieval/build_index.py --chunks data/processed/chunks_400.jsonl
```

Indexing takes about 17 minutes on CPU.

*(Your existing "FastAPI and Streamlit" section goes here, unchanged.)*

Evaluation:

```powershell
python src/evaluation/eval_retrieval.py --tag dense --retriever dense
python src/evaluation/eval_retrieval.py --tag hybrid --retriever hybrid
python src/evaluation/eval_retrieval.py --tag hybrid_rerank --retriever hybrid_rerank
python src/evaluation/eval_answers.py --tag rerank_llama --retriever hybrid_rerank
python -m pytest tests -q
```

## Repo layout

```
app/          FastAPI backend and Streamlit UI
src/ingestion extraction, chunking, corpus QC and pruning
src/retrieval embeddings, hybrid retriever, re-ranker
src/generation prompt, LLM wrapper, refusal logic
src/evaluation test-set tools, retrieval and answer metrics, judge
data/         sources.csv (the corpus list) and eval/ (test set and results)
tests/        unit tests
```

## Credits

All source documents are NASA technical reports from the NASA Technical Reports Server (ntrs.nasa.gov). This repo stores the list of reports, not the PDFs.