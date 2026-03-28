# Architectural Prototype for the AOSSIE BabyNest

This repository presents a functional Proof of Competence for the BabyNest project. It implements a Retrieval-Augmented Generation (RAG) pipeline using LangChain, ChromaDB, and Google Gemini to answer clinical questions grounded in medical guidelines.

## Setup and Execution

Install dependencies:
```bash
pip install -r requirements.txt
```

Set your Gemini API key:
```bash
export GEMINI_API_KEY="your_api_key_here"
```

Ensure a file named `clinical_guidelines.pdf` exists in the same directory.

Run the script:
```bash
python babynest_rag_poc.py
```

## Demonstration

The system is evaluated using four types of queries:

### 1. Factual Query (Blood Pressure Thresholds)
![Factual Query](q1.png)

### 2. Precision Query (Severe Hypertension)
![Precision Query](q2.png)

### 3. Reasoning Query (Management Precautions)
![Reasoning Query](q3.png)

### 4. Negative Query (Heart Rate, not present in document)
![Negative Query](q4.png)

The final query demonstrates that the system correctly outputs *"I do not know"*, proving that it avoids hallucination when information is absent.

## Why this prevents hallucination

Traditional LLMs generate answers from internal training data, which can lead to confident but incorrect medical advice.

This prototype avoids that by:

1. Converting clinical guidelines into embeddings stored in ChromaDB
2. Retrieving only the most relevant chunks for a given query
3. Restricting the LLM to answer strictly from this retrieved context

This ensures:

* answers are grounded in verified documents
* missing information is explicitly acknowledged
* unsafe or fabricated responses are minimized

This architecture directly aligns with BabyNest’s requirement for safe, explainable, and reliable AI-assisted pregnancy care.
