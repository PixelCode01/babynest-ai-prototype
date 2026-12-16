# BabyNest RAG prototype

A proof of concept I built for the AOSSIE BabyNest project. It answers questions about pregnancy care from a clinical guideline PDF, and only from that PDF: if the answer isn't in the document, it says it doesn't know.

It uses LangChain, a local Chroma vector store and Google Gemini for both embeddings and answers.

## How it works

1. The PDF is split into overlapping chunks of about 1000 characters.
2. Each chunk is embedded with Gemini and stored in `chroma_db/`. The index is built once and reused; it is rebuilt automatically when the PDF or the embedding model changes.
3. For each question, the 3 closest chunks are retrieved, numbered, and passed to the model with an instruction to answer strictly from them and cite the chunk behind each statement, like [1].
4. The answer is printed along with the chunks it was based on, under the same numbers and with page numbers, so each citation can be checked.

A plain LLM answers from whatever it learned in training, which for medical questions can mean a confident wrong answer. Limiting it to retrieved text, and showing that text, makes answers checkable and gives the model a clear way to say "I don't know".

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"   # GOOGLE_API_KEY also works
```

## Usage

Interactive mode:

```bash
python babynest_rag_poc.py
```

One question:

```bash
python babynest_rag_poc.py -q "What blood pressure counts as severe hypertension?"
```

Options:

| Flag | Default | Description |
| --- | --- | --- |
| `-q`, `--question` | | Ask one question and exit |
| `--pdf` | `clinical_guidelines.pdf` | Guideline PDF to index |
| `--db-dir` | `chroma_db/` | Where the index is stored |
| `--rebuild` | off | Rebuild the index even if it's up to date |
| `-k` | 3 | Number of chunks to retrieve |
| `--no-context` | off | Print only the answer |
| `--retriever` | `gemini` | `keyword` uses offline BM25 search instead of embeddings |

The models can be changed with `GEMINI_MODEL` (default `gemini-3-flash-preview`) and `GEMINI_EMBEDDING_MODEL` (default `models/gemini-embedding-2-preview`). Changing the embedding model rebuilds the index.

## Example queries

The included `clinical_guidelines.pdf` is a short sample document on blood pressure management in pregnancy.

**Factual: blood pressure thresholds**

![Factual query](docs/q1.png)

**Precision: severe hypertension**

![Precision query](docs/q2.png)

**Reasoning: management precautions**

![Reasoning query](docs/q3.png)

**Not in the document: heart rate**

![Negative query](docs/q4.png)

The last one is the important case. The document says nothing about heart rate, and the model answers that it does not know instead of making something up.

## Evaluation

`evaluate.py` runs the questions in `eval/questions.jsonl` and checks whether the
retrieved chunks contain the expected phrase (hit@k). Two questions have no
answer in the PDF; with `--answers` the script also generates answers and checks
that the model says it doesn't know for those.

```bash
python evaluate.py -k 1 --chunk-sizes 1000,300,150     # offline, BM25
python evaluate.py --retriever gemini --answers        # needs GEMINI_API_KEY
```

Offline results with the keyword retriever and one chunk per question:

| chunk size | chunks | hit@1 | avg context chars |
| --- | --- | --- | --- |
| 1000 | 2 | 100% | 763 |
| 300 | 4 | 90% | 258 |
| 150 | 10 | 70% | 110 |

Smaller chunks send about a seventh of the text to the model, but at 150
characters the answer often lands in a neighbouring chunk. With two chunks per
question, 1000 and 300 reach 100% and 150 reaches 90%. The sample document is a single page, so
treat these numbers as a check that the pipeline works rather than a benchmark;
the script is meant to be pointed at a real guideline PDF and question set.

## Tests

```bash
pip install pytest
pytest
```

The tests use fake embeddings and a fake chat model, so they run offline without an API key. They cover PDF chunking, reusing and rebuilding the index, and the retrieval chain.

## Note

This is a prototype for demonstrating the approach. It is not medical advice and should not be used for real clinical decisions.
