# FinBase Support Assistant (RAG)

## Run
    pip install -r requirements.txt
    python app.py        # http://localhost:8000
    python evaluate.py
    python -m unittest test_app

| Env var | Default | Purpose |
|---|---|---|
| LLM_API_KEY | unset | Enables generated answers; without it the top passage is shown verbatim |
| LLM_BASE_URL | https://api.openai.com/v1 | Any OpenAI-compatible endpoint |
| LLM_MODEL | gpt-4o-mini | Model name |
| MIN_COVERAGE | 0.4 | Refusal threshold |

## Architecture
PDFs → clean → section/FAQ chunks → deduplicate → TF-IDF + LSA vectors (NumPy, in memory) → BM25 + dense, rank fusion → coverage gate → LLM → answer with sources

- **Preprocessing:** restores ₹, strips FAQ metadata, removes repeated FAQs and boilerplate (digit-normalised).
- **Chunking:** one per section or FAQ; long ones use 20-line windows with 4 lines of overlap.
- **Embeddings:** LSA over character n-grams. Local and free, but weaker on paraphrase than a neural model.
- **Hallucination control:** coverage gate, context-only prompt, temperature 0, citations.
- **Follow-ups:** short or pronoun questions are prefixed with the previous question.

## API
POST /api/ask with {"question": "...", "history": []} returns answer, sources, confidence.

## Evaluation (16 questions, no LLM)
chunks=128 hit@4=1.00 MRR=0.91 correct=0.85 top_citation=0.85 numeric_grounded=1.00 refusal=0.67

Limits: the set is small, and the threshold was adjusted on it, so these numbers are optimistic. numeric_grounded only checks numbers. LLM answers are not yet evaluated.

## Known data conflicts
- Payments section 21 pays P2M delay compensation beyond T+5, but section 2 says beyond T+2.
- The savings manual lists the contactless limit as "₹5,00,0".
