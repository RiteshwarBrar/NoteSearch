# NoteSearch

A local, offline reading companion: ask questions about your course PDFs
and get answers grounded in — and cited to — the actual readings. Organize
PDFs into per-course "collections," switch between them, and everything
runs on your own machine. Nothing is sent to the cloud once setup is done.

## How it works

- **`app.py`** — the Flet desktop UI: collection management, file
  ingestion, and the question/answer screen.
- **`loader.py`** — the pipeline: loads PDFs (PyMuPDF), chunks them,
  embeds chunks locally, stores them in a per-collection Chroma vector
  store, and answers questions via a local Ollama model with inline
  citations.

## Requirements

- Python 3.12
- [Ollama](https://ollama.com) installed and running
- Internet access for the *one-time* setup steps below only — the app
  itself runs fully offline afterward

## One-time setup

### 1. Create a virtual environment and install dependencies

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Pull an Ollama model

```bash
ollama pull mistral
```

If your machine is memory-constrained, a smaller model will use
noticeably less RAM/CPU at some cost to citation accuracy and
answer quality — worth testing against your actual questions:

```bash
ollama pull llama3.2:3b
```

Whichever you choose, set it in `loader.py`:

```python
OLLAMA_MODEL = "mistral"   # or "llama3.2:3b", etc.
```

Make sure Ollama is actually running (`ollama serve`, or the Ollama
desktop app) before using NoteSearch — otherwise questions will fail
with a connection error.

### 3. Bundle the embedding model locally

This downloads `all-MiniLM-L6-v2` once and saves a local copy, so the
app never needs Hugging Face access at runtime:

```bash
python scripts/download_embedding_model.py
```

This creates `HF/models/all-MiniLM-L6-v2/`. `loader.py` reads from
this folder automatically (path resolved relative to the project,
regardless of where the app is launched from).

### 4. Configure environment variables

Create a `.env` file in the project root:

```
DATA_DIR=./data
CHROMA_PERSIST_DIR=./chroma_store
CHROMA_COLLECTION_NAME=default
```

These are only used by `loader.py`'s standalone `__main__` script
(`python loader.py`, for testing the pipeline directly). The Flet app
manages its own per-collection storage automatically and doesn't need
these set to run.

## Running the app

```bash
flet run app.py
```

This opens a native desktop window — no browser required.

### UI-only preview mode

To preview the interface without touching Ollama, Chroma, or the
embedding model at all (useful for checking layout changes quickly):

```bash
# macOS/Linux
NOTESEARCH_MOCK=1 flet run app.py

# Windows PowerShell
$env:NOTESEARCH_MOCK=1; flet run app.py

# Windows cmd
set NOTESEARCH_MOCK=1 && flet run app.py
```

## Using the app

1. **Create a collection** — name it after a course (e.g. "Classics 322")
2. **Select it**, then **Add PDFs** — each file is queued and processed
   one at a time; a queued file can be removed with the "x" before it
   starts processing (files already processing can't be interrupted)
3. **Ask a question** — the answer includes inline citations, with the
   matching source passages shown below it

Each collection's data lives in its own folder under the app's local
data directory (source PDFs + its own Chroma store), so collections are
fully independent — deleting one only removes that collection's data.

## Packaging as a standalone app

```bash
flet pack app.py --name NoteSearch
```

This bundles Python, your dependencies, and the Flet runtime into a
single executable. Make sure `HF/models/all-MiniLM-L6-v2/` (step 3
above) exists before packaging, since it needs to be included for the
app to work offline — check your packaging config includes non-code
assets like that folder and `loader.py`.

## Troubleshooting

- **"module 'flet' has no attribute ..." errors** — Flet's API has
  changed significantly across recent versions (file picker events,
  `ElevatedButton` → `Button`, `ft.app()` → `ft.run()`, `page.overlay`
  → `page.services`). Run `pip show flet` and check you're on a recent
  version; the code here targets 0.86.x.
- **Question just spins forever with no answer or error** — check the
  terminal running the app for a traceback. If Ollama isn't running,
  or a collection's stored vectors were embedded with a different
  model than the one currently configured (e.g. after switching to
  the bundled local embedding model), this can surface as a silent
  failure or a dimension-mismatch error. If you changed the embedding
  model after already ingesting PDFs into a collection, re-create
  that collection and re-add its files.
- **Ollama is slow or runs out of memory** — a 7B model like `mistral`
  needs real headroom on a CPU-only machine; if it's swapping to disk
  you'll see multi-minute response times. Try a smaller model (step 2)
  and compare.
- **`HF_HUB_OFFLINE` / Hugging Face warnings** — shouldn't occur once
  step 3 is done, since the app reads the bundled local copy and never
  contacts Hugging Face. If you still see Hub-related warnings, check
  `EMBEDDING_MODEL_PATH` in `loader.py` actually points to an existing
  folder.
