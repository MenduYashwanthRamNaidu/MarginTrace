# MarginTrace

MarginTrace checks a claim against research PDFs and shows the evidence behind its verdict. Enter a claim, choose a paper from your library or upload one, and click a citation to open the full PDF at the cited page. The quote is highlighted when it can be located on that page.

**Future AGI Hacks · Problem 05: Research and Knowledge Work · Track 01: Best Agent for a Real Job**

## The problem

When researchers review a report or an AI-generated summary, checking a single claim can mean opening several papers and hunting for the exact passage. A citation to an entire paper leaves the reviewer to figure out whether the source supports the claim, contradicts it, or leaves part of it unanswered.

MarginTrace turns that review into a claim-by-claim check. It searches the selected PDFs, verifies the proposed quotes, and returns a verdict with page-level citations. Reviewers can open the highlighted passage and check the evidence themselves.

## Quick start

You’ll need Git, Python 3.13 (the version used for the Windows demo), and a [Google AI Studio API key](https://aistudio.google.com/app/apikey). The commands below work in Windows Git Bash. On macOS or Linux, use `python3 -m venv .venv` followed by `source .venv/bin/activate`.

```bash
git clone https://github.com/MenduYashwanthRamNaidu/MarginTrace.git
cd MarginTrace
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set these values before starting the app. Turning tracing off here lets you run the app with only a Gemini key.

```dotenv
GOOGLE_API_KEY=your_google_api_key
PAPERCHECK_MODEL=gemini-3.5-flash-lite
MARGINTRACE_TRACING=false
```

`PAPERCHECK_MODEL` must name a Gemini model available to your key that supports structured JSON output. Keep your credentials in the local `.env` file.

```bash
python -m streamlit run app.py
```

1. Choose **Upload a PDF** and upload a text-based PDF up to 25 MB. You can use the [SQuAD paper](https://aclanthology.org/D16-1264.pdf) for a quick demo.
2. Enter `SQuAD v1.0 contains 107,785 question-answer pairs.` and click **Check claim**. Expect **Supported** with a citation.
3. Click the citation to open the PDF on the right. Use **×** to close it and return to the centered view.

The embedding model downloads on first use and its weights are reused while the app runs. Scanned PDFs without selectable text need OCR before upload.

## Add a paper library

Put text-based PDFs in `data/` and select **Paper library** in the app. The picker uses the filenames as labels. Type in the dropdown to find a paper, or select **All papers** to search the entire library. Uploaded PDFs are indexed for the current Streamlit session.

The PDFs for the bundled evals are downloaded separately. Keep these filenames so the case runner can resolve their paper IDs.

```bash
mkdir -p data
curl -fL https://aclanthology.org/2021.naacl-main.365.pdf -o data/qasper.pdf
curl -fL https://aclanthology.org/D16-1264.pdf -o data/squad.pdf
curl -fL https://aclanthology.org/Q19-1026.pdf -o data/natural_questions.pdf
```

## How the agent checks a claim

| Step | What happens |
| --- | --- |
| `retrieve_evidence` | PyMuPDF extracts page-numbered text blocks. Sentence Transformers ranks them by semantic similarity, and the graph adds nearby blocks from the same paper for context. |
| `draft_verdict` | Gemini proposes **Supported**, **Contradicted**, or **Insufficient evidence**, with an explanation and quotes tied to passage IDs. |
| `verify_verdict` | The graph checks that each quote appears in its cited passage. A second model call reviews whether the quotes justify the verdict. If verification fails, the graph returns **Insufficient evidence**. |

The agent treats paper text as source material and tells the model to establish every part of a claim before marking it supported. The quote check catches fabricated citations. The review call checks whether genuine quotes actually justify the verdict. Users can then inspect the page themselves. A verdict is limited by what the index retrieved and what the verifier could establish.

## Run the evals

With the three library PDFs in place and Gemini configured, run:

```bash
python -u run_evals.py
```

The six cases in [`evals/cases.json`](evals/cases.json) cover all three verdicts and all three papers. The runner checks the verdict and cited paper IDs. The SQuAD results case checks two facts in one claim. In the verified demo run, the question count came from PDF page 2 and the human F1 score from page 7.

**Verified baseline: 6/6 cases passed.** The first version of the cross-paper eval failed because it required QASPER to be the only cited paper. The answer correctly cited QASPER for its question-writing process and Natural Questions to explain which dataset used Google queries. The eval now requires the expected paper to be present when searching across the library. Extra sources still need a relevance review.

## Future AGI tracing and groundedness

To trace Streamlit runs, set the following in `.env` and restart the app. Get both credentials from the [Future AGI Keys page](https://app.futureagi.com/dashboard/keys).

```dotenv
MARGINTRACE_TRACING=true
FI_API_KEY=your_future_agi_api_key
FI_SECRET_KEY=your_future_agi_secret_key
FI_TRACES_URL=https://api.futureagi.com
```

Submit a claim and open **Observe → Tracing → margintrace**. The `margintrace.check_claim` span records the claim, the final explanation, and the verified quotes. Expand it to inspect the graph steps. To score a run with **Groundedness**, map `input` to `input.value`, `output` to `output.value`, and `context` to `margintrace.evidence`.

The SQuAD explanation passed Groundedness against its cited evidence. An edited explanation that introduced an unsupported collection date failed. The app sends relevant excerpts to Gemini for claim checking. When tracing is enabled, Future AGI can also receive the claim, excerpts, and outputs.

## Omega Studio and checkpoint recovery

[`langgraph.json`](langgraph.json) exposes the library-backed graph as `margintrace`. With the library PDFs in place, use the [Omega CLI](https://docs.futureagi.com/docs/omega/get-started/installation) from the project root:

```bash
mkdir -p .omega/serve
omega serve --project . --host 127.0.0.1 --port 8080 \
  --token-file .omega/serve/token --create-token-file
```

Open the signed-in Studio link printed in your terminal. In Graph view, select `draft_verdict` and press **b** to pause before that step. Then submit a claim in a fresh run. On Windows, Omega Studio successfully loaded the graph and paused. Its native **Continue** hit a checkpoint lookup error in the tested setup.

The verified Windows recovery demo uses LangGraph and SQLite directly. Start it with a live claim:

```bash
python -u resume_demo.py start \
  --claim "SQuAD v1.0 contains 107,785 question-answer pairs." \
  --paper-id squad
```

The process exits after retrieval and prints a thread ID. Copy it into a new command:

```bash
python -u resume_demo.py resume YOUR_THREAD_ID
```

The second process loads the saved claim and retrieved evidence from `.omega/resume-demo.sqlite`, then finishes the verdict. Omit `--paper-id` on `start` to search the whole library. Keep the checkpoint file and Studio bearer token local.

## Project layout

| File | Role |
| --- | --- |
| [`app.py`](app.py) | Streamlit interface, PDF uploads, and the evidence viewer |
| [`ingest.py`](ingest.py), [`semantic_retrieve.py`](semantic_retrieve.py) | PDF text extraction and local embedding search |
| [`graph.py`](graph.py), [`verdict.py`](verdict.py) | LangGraph orchestration and Gemini verdict verification |
| [`highlight.py`](highlight.py) | PDF quote highlighting |
| [`futureagi_tracing.py`](futureagi_tracing.py) | Optional trace export to Future AGI |
| [`omega_entry.py`](omega_entry.py), [`langgraph.json`](langgraph.json) | Omega Studio entry point |
| [`run_evals.py`](run_evals.py), [`resume_demo.py`](resume_demo.py) | Evaluation runner and SQLite recovery demo |
