import os
from collections import Counter

import fitz  # PyMuPDF
from langchain_core.documents import Document

DATA_DIR = "./data/classics322"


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


if __name__ == "__main__":
    documents = load_pdfs_from_directory(DATA_DIR)
    print(f"Loaded {len(documents)} pages.")
    # print(f"First page content: {documents[0].page_content}")
    # print(f"First page metadata: {documents[0].metadata}")

    with open("first_page.txt", "w", encoding="utf-8") as file:
        file.write(documents[0].page_content)