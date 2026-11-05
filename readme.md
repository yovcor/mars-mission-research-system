# Mars Mission Research Assistant
A RAG system that answers questions about human missions to Mars using NASA technical reports, with exact citations, refusal on out-of-scope questions, and RAGAS evaluation.
Status: in progress.

## Phase 8: Refusal calibration

The answer pipeline uses the dense retriever's top similarity as a conservative
pre-generation refusal gate; cross-encoder scores are not used as an
out-of-scope signal. On the 49-question `dev` evaluation, a threshold of `0.70`
would skip generation for 8 of 10 out-of-scope questions and add no refusals
among 39 answerable questions. The LLM still handles the two out-of-scope
queries above the threshold. The prompt also instructs it to answer when any
passage supports the requested fact, even if the wording differs.

The threshold was selected on `dev` and then evaluated once on the held-out
`test` split: 10 answerable questions had no false refusals, both out-of-scope
questions were declined by the gate before generation, and all generated
answers had valid citations (mean gold-citation precision `0.833`). The test
set was not used to tune the threshold; these results are preliminary because
the held-out split contains only two out-of-scope questions.

## FastAPI and Streamlit

Install dependencies and ensure the local Ollama model is available:

```powershell
pip install -r requirements.txt
ollama pull llama3.1:8b
```

Start the API and UI in separate terminals from the repository root:

```powershell
uvicorn app.api:app --reload
streamlit run app\streamlit_app.py
```

The API exposes `GET /health`, `POST /ask`, and interactive OpenAPI docs at
`/docs`. A request body is
`{"question": "How does nuclear thermal propulsion compare with chemical propulsion?", "k": 4}`.
The response includes the answer, citation metadata, and all retrieved source
passages with the cited passages marked. The UI displays the same information.

The runtime defaults to the `hybrid_rerank` retriever, Ollama, and the
`llama3.1:8b` model. Set `RAG_RETRIEVER`, `RAG_PROVIDER`, `RAG_LLM_MODEL`,
`RAG_MIN_SIM`, or `RAG_API_URL` in the environment or `.env` to override the
defaults. For Anthropic, set `RAG_PROVIDER=anthropic` and provide
`ANTHROPIC_API_KEY`.