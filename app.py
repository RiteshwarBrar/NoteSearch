"""
NoteSearch — Flet desktop UI

Run locally with:
    flet run app.py          # dev mode, opens native window
Package with:
    flet pack app.py --name NoteSearch

This file contains the UI and file/collection management.
All actual PDF parsing / chunking / embedding / retrieval logic
is in loader.py — this file just calls its functions.
"""

import json
import shutil
import threading
from pathlib import Path
from datetime import datetime

import flet as ft
import platformdirs
import queue
import uuid

from loader import ingest_pdf, query_collection, get_available_ollama_models
#   ingest_pdf(pdf_path, collection_dir) -> None
#       Loads the PDF, chunks it, embeds via HuggingFace all-MiniLM-L6-v2,
#       and persists into collection_dir/chroma_db.
#
#   query_collection(question, collection_dir, k=5, model="mistral") -> dict
#       Retrieves top-k chunks from collection_dir/chroma_db, builds a
#       cited prompt, and answers via Ollama (mistral). Returns:
#       {"question": str, "answer": str,
#        "sources": [{"filename", "page_number", "section_heading", "snippet"}, ...]}
#
#   MODEL_OPTIONS -> [{"id": "mistral", "label": "..."}, ...]
#   get_available_ollama_models() -> set of installed model tags (e.g. {"mistral:latest"})
#   is_model_available(model_id, installed) -> bool


APP_DIR = Path(platformdirs.user_data_dir("NoteSearch"))
COLLECTIONS_DIR = APP_DIR / "collections"
METADATA_FILE = APP_DIR / "collections.json"
COLLECTIONS_DIR.mkdir(parents=True, exist_ok=True)

# Local file/collection management — no database, just folders + a JSON index
def load_metadata() -> dict:
    if METADATA_FILE.exists():
        return json.loads(METADATA_FILE.read_text())
    return {}


def save_metadata(meta: dict) -> None:
    METADATA_FILE.write_text(json.dumps(meta, indent=2))


def create_collection(name: str) -> None:
    slug = name.strip().lower().replace(" ", "-")
    coll_dir = COLLECTIONS_DIR / slug
    (coll_dir / "source_pdfs").mkdir(parents=True, exist_ok=True)
    (coll_dir / "chroma_db").mkdir(parents=True, exist_ok=True)

    meta = load_metadata()
    meta[slug] = {"name": name, "created": datetime.now().isoformat(), "files": []}
    save_metadata(meta)


def delete_collection(slug: str) -> None:
    shutil.rmtree(COLLECTIONS_DIR / slug, ignore_errors=True)
    meta = load_metadata()
    meta.pop(slug, None)
    save_metadata(meta)


def add_file_to_collection(slug: str, filename: str) -> None:
    meta = load_metadata()
    meta[slug]["files"].append(filename)
    save_metadata(meta)

# ------------------------------- UI --------------------------------------
def main(page: ft.Page):
    page.title = "NoteSearch"
    page.window.width = 900
    page.window.height = 640
    page.padding = 0

    selected_slug = {"value": None}  # simple mutable holder for closures

    # ---- Left panel: collection list ----
    collection_list = ft.ListView(expand=True, spacing=4)

    def refresh_collection_list():
        collection_list.controls.clear()
        meta = load_metadata()
        for slug, info in meta.items():
            collection_list.controls.append(
                ft.ListTile(
                    title=ft.Text(info["name"]),
                    subtitle=ft.Text(f"{len(info['files'])} file(s)"),
                    selected=(slug == selected_slug["value"]),
                    on_click=lambda e, s=slug: select_collection(s),
                    trailing=ft.IconButton(
                        icon=ft.Icons.DELETE_OUTLINE,
                        on_click=lambda e, s=slug: handle_delete(s),
                    ),
                )
            )
        page.update()

    def handle_delete(slug: str):
        delete_collection(slug)
        if selected_slug["value"] == slug:
            selected_slug["value"] = None
            file_list.controls.clear()
            answer_text.value = ""
            sources_column.controls.clear()
        refresh_collection_list()

    new_collection_field = ft.TextField(label="New collection name", expand=True)

    def handle_create(e):
        name = new_collection_field.value.strip()
        if not name:
            return
        create_collection(name)
        new_collection_field.value = ""
        refresh_collection_list()

    # ---- Left panel: LLM Selection ----
        # Checked once at startup — a local HTTP call to Ollama, not the network.
    # If Ollama isn't running yet, this just comes back empty and every
    # option below is shown disabled rather than the app failing to launch.
    installed_models = get_available_ollama_models()
    model_options = []
    default_model = None
    for id, opt in enumerate(installed_models):
        if default_model is None:
            default_model = opt
        model_options.append(
            ft.DropdownOption(
                key=id,
                text=opt,
                disabled= not default_model,
            )
        )

    selected_model = {"value": default_model}

    def handle_model_change(e):
        selected_model["value"] = e.control.value

    model_dropdown = ft.Dropdown(
        label="Model",
        value=default_model,
        options=model_options,
        width=280,
    )
    model_dropdown.on_change = handle_model_change

    model_warning = ft.Text(
        "No Ollama models detected — install one with 'ollama pull <model>' and restart the app."
        if default_model is None else "",
        size=12,
        color=ft.Colors.RED_400,
    )
    # ---- Middle panel: files in the selected collection ----
    file_list = ft.ListView(expand=True, spacing=2)
    ingest_status = ft.Text("", italic=True, color=ft.Colors.GREY_600)

    file_picker = ft.FilePicker()
    page.services.append(file_picker)

    ingest_queue = queue.Queue()
    pending_items = {}

    def handle_cancel(item_id):
        item = pending_items.get(item_id)
        if not item or item["status"] == "processing":
            return
        item["status"] = "cancelled"
        if item["row"] in file_list.controls:
            file_list.controls.remove(item["row"])
        pending_items.pop(item_id, None)
        page.update()

    def make_file_row(item_id, name):
        status_text = ft.Text("queued…", size=12, color=ft.Colors.GREY_600)
        cancel_btn = ft.IconButton(
            icon=ft.Icons.CLOSE,
            icon_size=16,
            tooltip="Remove from queue",
            on_click=lambda e, iid=item_id: handle_cancel(iid),
        )
        row = ft.Row(
            [ft.Text(name, expand=True), status_text, cancel_btn],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        )
        return row, status_text, cancel_btn

    def ingest_worker():
        while True:
            item_id = ingest_queue.get()
            item = pending_items.get(item_id)
            if item is None or item["status"] == "cancelled":
                ingest_queue.task_done()
                continue

            item["status"] = "processing"
            item["status_text"].value = "processing…"
            item["cancel_btn"].disabled = True
            page.update()

            try:
                ingest_pdf(item["pdf_path"], item["coll_dir"])
                item["status_text"].value = "done"
            except Exception as ex:
                # An uncaught error would silently kill the thread and
                # stop all future ingestion for this session.
                item["status_text"].value = f"failed: {ex}"
            refresh_collection_list()
            page.update()
            ingest_queue.task_done()
            pending_items.pop(item_id, None)

    threading.Thread(target=ingest_worker, daemon=True).start()

    async def handle_pick_files(e):
        if not selected_slug["value"]:
            return
        files = await file_picker.pick_files(allow_multiple=True, allowed_extensions=["pdf"])
        if not files:
            return
        slug = selected_slug["value"]
        coll_dir = COLLECTIONS_DIR / slug

        for f in files:
            src = Path(f.path)
            dest = coll_dir / "source_pdfs" / src.name
            shutil.copy(src, dest)
            add_file_to_collection(slug, src.name)
            item_id = uuid.uuid4().hex
            row, status_text, cancel_btn = make_file_row(item_id, src.name)
            pending_items[item_id] = {
                "pdf_path": dest,
                "coll_dir": coll_dir,
                "status": "queued",
                "row": row,
                "status_text": status_text,
                "cancel_btn": cancel_btn,
            }
            file_list.controls.append(row)
            ingest_queue.put(item_id)
        page.update()


    add_pdf_btn = ft.Button(
        "Add PDFs",
        icon=ft.Icons.UPLOAD_FILE,
        on_click=handle_pick_files,
    )


    def select_collection(slug: str):
        selected_slug["value"] = slug
        meta = load_metadata()
        file_list.controls.clear()
        for fname in meta[slug]["files"]:
            file_list.controls.append(ft.Text(fname))
        answer_text.value = ""
        sources_column.controls.clear()
        refresh_collection_list()

    # ---- Right panel: ask a question ----
    question_field = ft.TextField(label="Ask about this collection", expand=True)
    answer_text = ft.Text(selectable=True, size=15)
    sources_column = ft.Column(spacing=8)
    loading_indicator = ft.ProgressRing(visible=False, width=18, height=18)

    def handle_ask(e):
        slug = selected_slug["value"]
        if not slug:
            answer_text.value = "Select a collection first."
            sources_column.controls.clear()
            page.update()
            return
        if not question_field.value.strip():
            answer_text.value = "Please enter a question."
            sources_column.controls.clear()
            page.update()
            return
        if not selected_model["value"]:
            answer_text.value = "No LLM model selected"
            sources_column.controls.clear()
            page.update()
            return

        loading_indicator.visible = True
        answer_text.value = ""
        sources_column.controls.clear()
        page.update()

        def run_query(question=question_field.value, coll_dir=COLLECTIONS_DIR / slug, model=selected_model["value"]):
                try:
                    result = query_collection(question, coll_dir, model=model) 
                    answer_text.value = result["answer"]
                    sources_column.controls.clear()
                    for i, s in enumerate(result.get("sources", []), start=1):
                        sources_column.controls.append(
                            ft.Container(
                                content=ft.Column([
                                    ft.Text(
                                        f"{i}. {s.get('filename', 'Unknown')} — "
                                        f"p.{s.get('page_number', '?')}  ({s.get('section_heading', '')})",
                                        weight=ft.FontWeight.W_600,
                                    ),
                                    ft.Text(s.get("snippet", ""), italic=True, size=13,
                                            color=ft.Colors.GREY_700),
                                ]),
                                padding=8,
                                border=ft.Border.only(left=ft.BorderSide(2, ft.Colors.BLUE_GREY_200)),
                            )
                        )
                except Exception as ex:
                    answer_text.value = f"Something went wrong: {ex}"
                    sources_column.controls.clear()
                finally:
                    loading_indicator.visible = False
                    page.update()

        threading.Thread(target=run_query, daemon=True).start()

    # ---- Layout ----
    left_panel = ft.Container(
        width=240,
        bgcolor=ft.Colors.BLUE_GREY_50,
        padding=12,
        content=ft.Column([
            ft.Text("Collections", weight=ft.FontWeight.BOLD, size=16),
            ft.Row([new_collection_field, ft.IconButton(icon=ft.Icons.ADD, on_click=handle_create)]),
            ft.Divider(),
            collection_list,
            ft.Divider(),
            model_dropdown,
            model_warning,
        ], expand=True),
    )

    middle_panel = ft.Container(
        width=220,
        padding=12,
        content=ft.Column([
            ft.Text("Files", weight=ft.FontWeight.BOLD, size=16),
            add_pdf_btn,
            ingest_status,
            ft.Divider(),
            file_list,
        ], expand=True),
    )

    right_panel = ft.Container(
        expand=True,
        padding=16,
        content=ft.Column([
            ft.Row([question_field, ft.Button("Ask", on_click=handle_ask), loading_indicator]),
            ft.Divider(),
            ft.Text("Answer", weight=ft.FontWeight.BOLD, size=13, color=ft.Colors.GREY_600),
            answer_text,
            ft.Divider(),
            ft.Text("Sources", weight=ft.FontWeight.BOLD, size=13, color=ft.Colors.GREY_600),
            sources_column,
        ], scroll=ft.ScrollMode.AUTO, expand=True),
    )

    page.add(ft.Row([left_panel, middle_panel, right_panel], expand=True))
    refresh_collection_list()
    

ft.run(main)