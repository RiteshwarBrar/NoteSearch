# NoteSearch

A local, offline reading companion: ask questions about your course PDFs
and get answers grounded in — and cited to — the actual readings. Organize
PDFs into per-course "collections," switch between them, and everything
runs on your own machine. Nothing is sent to the cloud once setup is done.

## How it works

- **`app.py`** — the Flet desktop UI: collection management, file
  ingestion queue with live per-file status, and the question/answer screen.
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

You can pull as many models as you like. When the app starts, it asks
Ollama which models are installed and lists them in the **Model**
dropdown at the bottom of the collections panel; the first one found is
selected by default. Switch models any time from the dropdown.

Notes:

- Models are detected **once at startup**. If you pull a new model while
  the app is open, restart the app to see it.
- If no models are found, a red warning appears under the dropdown and
  questions are disabled until you install one.
- Make sure Ollama is actually running (`ollama serve`, or the Ollama
  desktop app) before launching NoteSearch — otherwise the model list
  will come back empty and questions will fail with a connection error.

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

1. **Create a collection** — type a name (e.g. "Classics 322") and press
   **+**. Names are turned into a folder-safe form internally
   ("Classics 322" → `classics-322`), so two names that differ only in
   capitalization or spacing count as the same collection and the second
   is rejected.
2. **Select it** — clicking a collection swaps the collections panel for
   that collection's file panel. Use the **back arrow** at the top of the
   file panel to return to the collection list.
3. **Add PDFs** — pick one or more files (max 50 MB each). Each file is
   copied into the collection and processed one at a time. See
   [File statuses](#file-statuses) below.
4. **Ask a question** — the answer includes inline citations, with the
   matching source passages (file, page, section heading, snippet) shown
   below it.

Each collection's data lives in its own folder, so collections are fully
independent — deleting one only removes that collection's data.

### File statuses

Every file in a collection shows its current state, and the list updates
live as files move through the queue:

| Status | Meaning | Button shown |
|---|---|---|
| `queued` | Waiting for its turn | **x** — removes it from the queue and deletes its copy |
| `processing` | Being chunked and embedded | Delete is disabled (can't be interrupted) |
| done (check mark) | Searchable | **Delete** — removes the file and its vectors |
| `failed` | Ingestion didn't finish | **Delete** — remove it, then add the file again |

Things worth knowing:

- **Adding a file with the same name as an existing one replaces it.**
  The old copy and its vectors are removed first, then the new file is
  ingested. A file that is currently queued or processing can't be
  re-added until it finishes.
- **If ingestion fails**, any partially stored chunks for that file are
  cleaned up and the file is marked `failed`, so a retry starts clean.
- **If the app is closed mid-ingestion**, files that were `queued` or
  `processing` are marked `failed` ("interrupted") on the next launch,
  since the queue doesn't survive a restart. Delete and re-add them.

## Where your data is stored

NoteSearch keeps everything in your operating system's standard
per-user app data folder — **not** next to the code:

| OS | Location |
|---|---|
| Windows | `C:\Users\<you>\AppData\Local\NoteSearch` |
| macOS | `~/Library/Application Support/NoteSearch` |
| Linux | `~/.local/share/NoteSearch` |

(`AppData`, `Library`, and `.local` are hidden folders by default.)

Layout inside that folder:

```
NoteSearch/
├── collections.json              # index: collections, their files, and each file's status
└── collections/
    └── <collection-name>/
        ├── source_pdfs/          # copies of the PDFs you added
        └── chroma_db/            # that collection's vector store
```

- **`collections.json`** is the app's index. It records each collection's
  display name, creation time, and its files with a status
  (`queued` / `processing` / `done` / `failed`). There is no database;
  the file is written atomically so a crash mid-save won't leave a
  half-written index.
- **PDFs are copied**, not moved. Your originals stay wherever they
  were, and removing a file in the app never touches the original.
- To start completely fresh, close the app and delete this folder.

## Packaging as a standalone app

```bash
flet pack app.py --name NoteSearch
```

This bundles Python, your dependencies, and the Flet runtime into a
single executable. Make sure `HF/models/all-MiniLM-L6-v2/` (step 3
above) exists before packaging, since it needs to be included for the
app to work offline — check your packaging config includes non-code
assets like that folder and `loader.py`.

User data is stored in the app data folder described above, so it
survives moving or repackaging the app.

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
- **The Model dropdown is empty / "No Ollama models detected"** — Ollama
  wasn't running (or had no models) when NoteSearch started. Start
  Ollama, run `ollama pull <model>` if needed, then restart the app.
- **A file shows `failed`** — hover or check the terminal for the reason
  (corrupt or image-only PDFs are common causes). Delete the row and
  re-add the file once the cause is fixed.
- **A file is stuck on `queued`** — only one file is processed at a
  time, so it's waiting behind a large file. If nothing is moving, check
  the terminal for a traceback from the ingestion step.
- **I can't find my collections folder** — it isn't beside `app.py`; see
  [Where your data is stored](#where-your-data-is-stored). On Windows
  with Python from the Microsoft Store, the folder may be redirected to a
  sandboxed path under
  `AppData\Local\Packages\PythonSoftwareFoundation.Python...\LocalCache\Local\NoteSearch`.
- **Ollama is slow or runs out of memory** — a 7B model like `mistral`
  needs real headroom on a CPU-only machine; if it's swapping to disk
  you'll see multi-minute response times. Try a smaller model (step 2)
  and compare.
- **`HF_HUB_OFFLINE` / Hugging Face warnings** — shouldn't occur once
  step 3 is done, since the app reads the bundled local copy and never
  contacts Hugging Face. If you still see Hub-related warnings, check
  `EMBEDDING_MODEL_PATH` in `loader.py` actually points to an existing
  folder.