import os
from pathlib import Path
import traceback
from dotenv import load_dotenv
from collections import Counter
import ollama
import sys
import pymupdf
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate
import pyinstaller_imports  # noqa: F401

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR")
MAX_CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME")
OLLAMA_MODEL = "mistral"
DEFAULT_COLLECTION_NAME = "collection"

# Three tiers offered in the UI's model picker. Chosen deliberately as models 
# known for solid instruction-following at their parameter count.
# MODEL_OPTIONS = [
#     {"id": "mistral", "label": "Mistral 7B"},
#     {"id": "llama3.2:3b", "label": "Llama 3.2 3B"},
#     {"id": "llama3.2:1b", "label": "Llama 3.2 1B"},
# ]
# TO-DO: retry grabbing the list of modles on a button click, so the UI can show the latest available models without restarting the app.

def get_available_ollama_models() -> set:
    """Return a set of model IDs available in the local Ollama installation."""
    try:
        models = ollama.list()
        return (m["model"] for m in models["models"])
    except Exception:
        return set()
if getattr(sys, "frozen", False): # running as a packaged app
    BASE_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
else: # running as a script
    BASE_DIR = Path(__file__).resolve().parent
EMBEDDING_MODEL_PATH = BASE_DIR / "HF" / "models" / "all-MiniLM-L6-v2"

_embedding_function = None

def get_embedding_function():
    global _embedding_function
    if _embedding_function is None:
        if not EMBEDDING_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Bundled embedding model not found at {EMBEDDING_MODEL_PATH}. "
                "Expected a local copy of all-MiniLM-L6-v2 saved there — see "
                "the one-time SentenceTransformer(...).save(...) step used to "
                "bundle it."
            )
        _embedding_function = HuggingFaceEmbeddings(model_name=str(EMBEDDING_MODEL_PATH))
    return _embedding_function


def extract_page_spans(page):
    """Extract text spans with font size / bold info from a single page."""
    spans = []
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                text = span["text"].strip()
                if text:
                    spans.append({
                        "text": text,
                        "size": round(span["size"], 1),
                        "bold": bool(span["flags"] & 2**4),
                        "y": span["bbox"][1],
                    })
    return spans


def get_body_font_size(spans):
    """Most common font size on the page = assumed body text size."""
    if not spans:
        return None
    sizes = [s["size"] for s in spans]
    return Counter(sizes).most_common(1)[0][0]


def find_heading_for_page(spans, body_size, size_threshold=1.15):
    """
    Pick the most likely heading on the page:
    - font size notably larger than body text, OR
    - bold and larger-or-equal to body text
    - prefer the topmost (smallest y) such span
    """
    if not spans or body_size is None:
        return None

    candidates = [
        s for s in spans
        if s["size"] >= body_size * size_threshold
        or (s["bold"] and s["size"] >= body_size)
    ]
    if not candidates:
        return None

    candidates.sort(key=lambda s: s["y"])
    return candidates[0]["text"]


def load_pdf_with_headings(filepath: str):
    """Load a single PDF, using the TOC/bookmarks for headings when available,
    falling back to font-size heuristics otherwise."""
    doc = pymupdf.open(filepath)
    filename = os.path.basename(filepath)
    documents = []

    toc = doc.get_toc()  # [[level, title, page_number], ...], page_number is 1-indexed
    page_to_toc_heading = {}
    for _level, title, page_num in toc:
        page_to_toc_heading[page_num] = title

    use_toc = bool(page_to_toc_heading)
    last_known_heading = "Unknown"

    for page_num in range(len(doc)):
        page = doc[page_num]
        actual_page = page_num + 1

        if use_toc:
            if actual_page in page_to_toc_heading:
                last_known_heading = page_to_toc_heading[actual_page]
        else:
            spans = extract_page_spans(page)
            body_size = get_body_font_size(spans)
            heading = find_heading_for_page(spans, body_size)
            if heading:
                last_known_heading = heading

        documents.append(Document(
            page_content=page.get_text(),
            metadata={
                "source": filepath,
                "filename": filename,
                "page_number": actual_page,
                "section_heading": last_known_heading,
            }
        ))

    doc.close()
    return documents


def load_pdfs_from_directory(directory: str):
    all_docs = []
    for root, _dirs, files in os.walk(directory):
        for fname in files:
            if fname.lower().endswith(".pdf"):
                filepath = os.path.join(root, fname)
                all_docs.extend(load_pdf_with_headings(filepath))
    return all_docs


def chunk_documents(documents):
    """
    Two-pass chunking:
    1. MarkdownHeaderTextSplitter splits each page along its section_heading,
       so chunks align with real document structure.
    2. RecursiveCharacterTextSplitter caps any oversized section chunk at
       MAX_CHUNK_SIZE, so nothing blows past embedding/context limits.
    Original page-level metadata (filename, page_number, source) is
    re-attached after both passes, since it doesn't survive the Markdown
    conversion automatically.
    """
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("##", "section_heading")],
        strip_headers=False,
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
    )

    final_chunks = []

    for doc in documents:
        
        heading = doc.metadata.get("section_heading", "Unknown")
        markdown_text = f"## {heading}\n\n{doc.page_content}"

        # Pass 1: split along the heading (usually yields 1 chunk per page,
        # since each page only has one heading in this snippet form)
        section_chunks = markdown_splitter.split_text(markdown_text)

        for section_chunk in section_chunks:
            # Pass 2: cap size if the section content is too long
            sized_chunks = size_splitter.split_text(section_chunk.page_content)

            for text in sized_chunks:
                final_chunks.append(Document(
                    page_content=text,
                    metadata={
                        "source": doc.metadata.get("source"),
                        "filename": doc.metadata.get("filename"),
                        "page_number": doc.metadata.get("page_number"),
                        "section_heading": heading,
                    }
                ))

    return final_chunks


def build_vectorstore(chunks, persist_directory: str = None, collection_name: str = None):
    """Embed chunks and persist them into a local Chroma vector store.
    persist_directory / collection_name default to the env-var globals
    (CHROMA_PERSIST_DIR / CHROMA_COLLECTION_NAME) so the standalone
    __main__ script below keeps working unchanged. The Flet UI passes
    its own per-collection values explicitly instead.

    """

    persist_directory = persist_directory or CHROMA_PERSIST_DIR
    collection_name = collection_name or CHROMA_COLLECTION_NAME

    embedding_function = get_embedding_function()

    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=persist_directory,
    )
    vectorstore.add_documents(chunks)
    return vectorstore


def query_chunks(question: str, vectorstore=None, k: int = 5, persist_directory: str = None, collection_name: str = None):
    """Embed a question and return the top-k most similar chunks from Chroma.
    Pass an existing `vectorstore` if you already have one in memory.
    Otherwise this reconnects to a persisted Chroma store on disk —
    persist_directory / collection_name default to the env-var globals,
    or pass explicit values to target a specific collection.
    """
    if vectorstore is None:

        persist_directory = persist_directory or CHROMA_PERSIST_DIR
        collection_name = collection_name or CHROMA_COLLECTION_NAME

        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=get_embedding_function(),
            persist_directory=persist_directory,
        )
 
    results = vectorstore.similarity_search(question, k=k)
    return results


PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a course assistant helping a student understand literature texts.

    Below are excerpts retrieved from the course readings. Some may be irrelevant to the question.

    <context>
    {context}
    </context>

    Question: {question}

    Instructions:
    - Use only the excerpts above, not outside knowledge.
    - Consider every excerpt, and use all that help answer the question. Ignore the rest.
    - Start with a direct answer in 1-2 sentences.
    - Then explain it in 1-3 paragraphs, giving supporting details from the excerpts and how they connect to the question.
    - If only one excerpt is relevant, keep the answer short. Do not pad it.
    - After each claim, cite the filename and page shown on that excerpt, like this: (filename, page N).
    - If the excerpts answer only part of the question, answer that part and state what is missing. If they answer none of it, say so.

    Answer:""",
)
 
def build_prompt(question: str, chunks) -> str:
    """Assemble the final prompt string: retrieved chunks (with source
    metadata) + the question + citation instructions, using PROMPT_TEMPLATE.
    """
    context_blocks = []
    for chunk in chunks:
        meta = chunk.metadata
        source_label = f"{meta.get('filename')}, page {meta.get('page_number')}"
        context_blocks.append(f"[Source: {source_label}]\n{chunk.page_content}")
 
    context = "\n\n---\n\n".join(context_blocks)
    return PROMPT_TEMPLATE.format(context=context, question=question)

def _chunks_to_sources(chunks) -> list[dict]:
    return [
        {
            "filename": c.metadata.get("filename"),
            "page_number": c.metadata.get("page_number"),
            "section_heading": c.metadata.get("section_heading"),
            "snippet": c.page_content[:220].strip() + ("…" if len(c.page_content) > 220 else ""),
        }
        for c in chunks
    ]

def generate_answer(question: str, vectorstore=None, k: int = 5, persist_directory: str = None, collection_name: str = None, model: str = OLLAMA_MODEL):
    """Full RAG step: retrieve top-k chunks for the question, build a
    grounded prompt with citation instructions, and send it to one of the LLMs
    running locally via Ollama.
 
    Generator. Yields {"type": "token", "text": str} for each piece of the
    answer, then one final {"type": "sources", "sources": [...]}.
    """
    chunks = query_chunks( question, vectorstore=vectorstore, k=k, persist_directory=persist_directory, collection_name=collection_name)

    prompt = build_prompt(question, chunks)
    llm = OllamaLLM(model=model, temperature=0.1)
    for token in llm.stream(prompt):
        yield {"type": "token", "text": token}
    yield {"type": "sources", "sources": _chunks_to_sources(chunks)}


# UI integration points — called directly by app.py (Flet), each background-
# threaded there. These just wire the pipeline above to a specific
# collection's own directory instead of the global env-var settings.
def _index_exists(collection_dir) -> bool:
    """Check if a Chroma index exists in the given collection_dir."""
    chroma_dir = Path(collection_dir) / "chroma_db"
    return chroma_dir.is_dir() and any(chroma_dir.iterdir())

def _open_vectorstore(collection_dir, collection_name: str | None = None) -> Chroma:
    return Chroma(
        collection_name=collection_name or DEFAULT_COLLECTION_NAME,
        persist_directory=str(Path(collection_dir) / "chroma_db"),
    )

def list_indexed_files(collection_dir, collection_name: str | None = None) -> set[str] | None:
    if not _index_exists(collection_dir):
        return set()
    try:
        data = _open_vectorstore(collection_dir, collection_name).get(include=["metadata"])
        return {m["filename"] for m in (data["metadatas"] or [])
                if m and m.get("filename")}
    except Exception:
        traceback.print_exc()
        return None
    
def delete_pdf(filename, collection_dir, strict: bool = False) -> None:
    """Delete a PDF and its associated Chroma store from a collection."""
    if not _index_exists(collection_dir):
        return
    try:
        store = _open_vectorstore(collection_dir)
        ids = store.get(where={"filename": filename}, include=[])["ids"]
        if ids:
            store.delete(ids=ids)
    except Exception:
        traceback.print_exc()
        if strict:
            raise
    
    # vectorstore = Chroma(
    #     collection_name=collection_name or DEFAULT_COLLECTION_NAME,
    #     embedding_function=get_embedding_function(),
    #     persist_directory=str(Path(collection_dir) / "chroma_db"),
    # )
    # ids = vectorstore.get(where={"filename": filename})["ids"]
    # if ids:
    #     vectorstore.delete(ids=ids)

def ingest_pdf(pdf_path, collection_dir) -> None:
    """Process one PDF (load -> chunk -> embed) into collection_dir's
    own Chroma store, at collection_dir/chroma_db."""
    delete_pdf(Path(pdf_path).name, collection_dir, strict=True)
    documents = load_pdf_with_headings(str(pdf_path))
    chunks = chunk_documents(documents)
    persist_dir = str(Path(collection_dir) / "chroma_db")
    build_vectorstore(chunks, persist_directory=persist_dir, collection_name=DEFAULT_COLLECTION_NAME)

def query_collection(question: str, collection_dir, k: int = 5, model: str = OLLAMA_MODEL) -> dict:
    """Answer a question scoped to one collection's Chroma store."""
    persist_dir = str(Path(collection_dir) / "chroma_db")
    return generate_answer(
        question, k=k, persist_directory=persist_dir, collection_name=DEFAULT_COLLECTION_NAME, model=model
    )

if __name__ == "__main__":
    documents = load_pdfs_from_directory(DATA_DIR)
    chunks = chunk_documents(documents)
    with open("chunks_preview.txt", "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks):
            f.write(f"--- Chunk {i} ---\n")
            f.write(f"Metadata: {chunk.metadata}\n")
            f.write(f"Content:\n{chunk.page_content}\n\n")

    with open("first_page.txt", "w", encoding="utf-8") as file:
        file.write(documents[0].page_content)

    vectorstore = build_vectorstore(chunks)
    print(f"Persisted {len(chunks)} chunks to Chroma at '{CHROMA_PERSIST_DIR}'.")