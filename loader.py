import os
from dotenv import load_dotenv
from collections import Counter

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import OllamaLLM
from langchain_core.prompts import PromptTemplate

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR")
MAX_CHUNK_SIZE = 1000
CHUNK_OVERLAP = 300

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME")
OLLAMA_MODEL = "mistral"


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
                        "bold": bool(span["flags"] & 2**4),  # bit 4 = bold
                        "y": span["bbox"][1],  # vertical position, for ordering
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

    candidates.sort(key=lambda s: s["y"])  # topmost first
    return candidates[0]["text"]


def load_pdf_with_headings(filepath: str):
    """Load a single PDF, using the TOC/bookmarks for headings when available,
    falling back to font-size heuristics otherwise."""
    doc = fitz.open(filepath)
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
        actual_page = page_num + 1  # 1-indexed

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
        # Wrap the page's heading + content as a small Markdown snippet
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


def build_vectorstore(chunks):
    """Embed chunks and persist them into a local Chroma vector store.
    Uses a local sentence-transformers model (no API key / network needed
    after the first download) so it works offline for the class project.
    """
    embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    vectorstore = Chroma(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=embedding_function,
        persist_directory=CHROMA_PERSIST_DIR,
    )
    vectorstore.add_documents(chunks)
    return vectorstore

def query_chunks(question: str, vectorstore=None, k: int = 5):
    """Embed a question and return the top-k most similar chunks from Chroma.
 
    Pass an existing `vectorstore` if you already have one in memory
    (e.g. right after build_vectorstore()). If omitted, this reconnects
    to the persisted Chroma store on disk, so you don't need to re-run
    the full load/chunk/embed pipeline just to ask a question.
    """
    if vectorstore is None:
        embedding_function = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embedding_function,
            persist_directory=CHROMA_PERSIST_DIR,
        )
 
    results = vectorstore.similarity_search(question, k=k)
    return results


PROMPT_TEMPLATE = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a course assistant answering questions about classics322 texts.
Answer the question using ONLY the context provided below. Do not use any
outside knowledge. If the context does not contain enough information to
answer, say so explicitly instead of guessing.
 
For every claim you make, cite the source it came from in this format:
(filename, page N).
 
Context:
{context}
 
Question: {question}
 
Answer (with inline citations after each claim):""",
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

def generate_answer(question: str, vectorstore=None, k: int = 5) -> dict:
    """Full RAG step: retrieve top-k chunks for the question, build a
    grounded prompt with citation instructions, and send it to Mistral
    running locally via Ollama. Single entry point for the whole
    pipeline: retrieval + generation with citations
 
    Returns a dict:
        {
            "question": str,
            "answer": str,           # the model's cited answer
            "sources": list[dict],   # metadata for each retrieved chunk
        }
    """
    chunks = query_chunks(question, vectorstore=vectorstore, k=k)
 
    prompt = build_prompt(question, chunks)
    llm = OllamaLLM(model=OLLAMA_MODEL)
    answer = llm.invoke(prompt)
 
    sources = [
        {
            "filename": chunk.metadata.get("filename"),
            "page_number": chunk.metadata.get("page_number"),
            "section_heading": chunk.metadata.get("section_heading"),
        }
        for chunk in chunks
    ]
 
    return {
        "question": question,
        "answer": answer,
        "sources": sources,
    }

if __name__ == "__main__":
    documents = load_pdfs_from_directory(DATA_DIR)
    # print(f"Loaded {len(documents)} pages.")
    # print(f"First page content: {documents[0].page_content}")
    # print(f"First page metadata: {documents[0].metadata}")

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