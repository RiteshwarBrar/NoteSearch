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
import os
import shutil
import threading
from pathlib import Path
from datetime import datetime

import flet as ft
import platformdirs
import queue
import uuid
import asyncio

from loader import ingest_pdf, delete_pdf, query_collection, get_available_ollama_models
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


APP_DIR = Path(platformdirs.user_data_dir("NoteSearch", appauthor=False))
COLLECTIONS_DIR = APP_DIR / "collections"
METADATA_FILE = APP_DIR / "collections.json"
COLLECTIONS_DIR.mkdir(parents=True, exist_ok=True)
MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB

_meta_lock = threading.RLock()  # for thread-safe metadata access

# Local file/collection management — no database, just folders + a JSON index
def load_metadata() -> dict:
    with _meta_lock:
        if METADATA_FILE.exists():
            return json.loads(METADATA_FILE.read_text())
    return {}

def save_metadata(meta: dict) -> None:
    tmp_file = METADATA_FILE.with_suffix(".tmp")
    tmp_file.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_file, METADATA_FILE)  # atomic write

def create_collection(name: str) -> bool:
    slug = name.strip().lower().replace(" ", "-")
    with _meta_lock:
        meta = load_metadata()
        if slug in meta:
            return False # already exists
        coll_dir = COLLECTIONS_DIR / slug
        (coll_dir / "source_pdfs").mkdir(parents=True, exist_ok=True)
        (coll_dir / "chroma_db").mkdir(parents=True, exist_ok=True)
        meta[slug] = {"name": name, "created": datetime.now().isoformat(), "files": {}}
        save_metadata(meta)
    return True

def delete_collection(slug: str) -> None:
    shutil.rmtree(COLLECTIONS_DIR / slug, ignore_errors=True)
    with _meta_lock:
        meta = load_metadata()
        meta.pop(slug, None)
        save_metadata(meta)

def file_exists_in_collection(slug: str, filename: str) -> bool:
    with _meta_lock:
        return filename in load_metadata().get(slug, {}).get("files", {})

def set_file_status(slug: str, filename: str, status: str, error: str | None = None) -> None:
    with _meta_lock:
        meta = load_metadata()
        if slug not in meta:
            return
        entry = meta[slug]["files"].setdefault(filename, {"added": datetime.now().isoformat()})
        entry["status"] = status
        if error:
            entry["error"] = error
        else:
            entry.pop("error", None)
        save_metadata(meta)

def remove_file_from_collection(slug: str, filename: str) -> None:
    coll_dir = COLLECTIONS_DIR / slug
    delete_pdf(filename, coll_dir)
    (coll_dir / "source_pdfs" / filename).unlink(missing_ok=True)
    with _meta_lock:
        meta = load_metadata()
        meta.get(slug, {}).get("files", {}).pop(filename, None)
        save_metadata(meta)

def recover_on_startup():
    with _meta_lock:
        meta = load_metadata()
        for info in meta.values():
            if isinstance(info["files"], list):          # old format
                info["files"] = {n: {"status": "done"} for n in info["files"]}
            for entry in info["files"].values():
                if entry.get("status") in ("queued", "processing"):
                    entry["status"], entry["error"] = "failed", "interrupted"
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
        rows = []
        meta = load_metadata()
        for slug, info in meta.items():
            rows.append(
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
        collection_list.controls = rows
        page.update()

    def handle_delete(slug: str):
        delete_collection(slug)
        if selected_slug["value"] == slug:
            selected_slug["value"] = None
            file_list.controls.clear()
            answer_text.value = ""
            sources_column.controls.clear()
        refresh_collection_list()
        set_file_section_title()

    new_collection_field = ft.TextField(label="New collection name", expand=True, border_color=ft.Colors.GREY_600)

    def handle_create(e):
        name = new_collection_field.value.strip()
        if not name:
            return
        if not create_collection(name):
            new_collection_field.error_text = "A collection with that name already exists"
            page.update()
            return
        new_collection_field.value = ""
        new_collection_field.error_text = None
        refresh_collection_list()
        set_file_section_title()

    # ---- Left panel: LLM Selection ----
        # Checked once at startup — a local HTTP call to Ollama, not the network.
    # If Ollama isn't running yet, this just comes back empty and every
    # option below is shown disabled rather than the app failing to launch.
    installed_models = get_available_ollama_models()
    model_options = []
    default_model = None
    for opt in installed_models:
        if default_model is None:
            default_model = opt
        model_options.append(
            ft.DropdownOption(
                key=opt,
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
        border_color=ft.Colors.GREY_600,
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
    _status_lock = threading.Lock()  # for thread-safe status updates

    def remove_file_entry(slug: str, filename: str):
        with _meta_lock:
            meta = load_metadata()
            meta.get(slug, {}).get("files", {}).pop(filename, None)
            save_metadata(meta)

    def handle_cancel(slug: str, fname: str):
        with _status_lock:
            target = next(
                (iid for iid, item in pending_items.items()
                if item["slug"] == slug and item["pdf_path"].name == fname and item["status"] == "queued"),
                None,
            )
            if target is None:
                return
            pending_items.pop(target)
        (COLLECTIONS_DIR / slug / "source_pdfs" / fname).unlink(missing_ok=True)
        remove_file_entry(slug, fname)
        refresh_file_list()
        refresh_collection_list()

    def make_file_row(slug: str, fname: str, info: dict):
        status = info.get("status", "failed")
        colors = {"queued": ft.Colors.GREY_600, "processing": ft.Colors.AMBER_400,
              "done": ft.Colors.GREEN_400, "failed": ft.Colors.RED_400}
        
        cancel_btn = ft.IconButton(
            icon=ft.Icons.CLOSE,
            icon_size=16,
            tooltip="Remove from queue",
            on_click=lambda e, s=slug, f=fname: handle_cancel(s, f),
        )
        delete_btn = ft.IconButton(
            icon=ft.Icons.DELETE_OUTLINE,
            icon_size=16,
            tooltip="Delete from collection",
            disabled=(status == "processing"),
            on_click=lambda e, s=slug, f=fname: page.run_task(handle_remove_file,s, f),
        )
        action_button = cancel_btn if status == "queued" else delete_btn

        status_text = ft.Text(status, color=colors[status]) 
        row = ft.Row(
            [ft.Text(fname, expand=True), status_text, action_button],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        )
        return ft.Container(
            content=row,
            bgcolor="#282f39",
            border=ft.Border.all(1, "#282f39"),
            border_radius=6,
            padding=10,
        )
    def refresh_file_list():
        rows = []
        slug = selected_slug["value"]
        if slug:
            meta = load_metadata()
            for fname, info in meta.get(slug, {}).get("files", {}).items():
                rows.append(make_file_row(slug, fname, info))
        file_list.controls = rows
        page.update()

    async def refresh_ui():
        refresh_file_list()
        refresh_collection_list()

    def ingest_worker():
        while True:
            item_id = ingest_queue.get()
            try:
                with _status_lock:
                    item = pending_items.get(item_id)
                    if item is None or item["status"] != "queued":
                        # ingest_queue.task_done()
                        continue
                    # check if collection exists in metadata, if not, remove from pending_items queued for that collection and continue
                    if item["slug"] not in load_metadata():
                        with _status_lock:
                            pending_items.pop(item_id, None)
                        continue
                    item["status"] = "processing"
                slug, fname = item["slug"], item["pdf_path"].name
                set_file_status(slug, fname, "processing")
                page.run_task(refresh_ui)  

                try:
                    ingest_pdf(item["pdf_path"], item["coll_dir"])
                    set_file_status(slug, fname, "done")
                except Exception as ex:
                    try:
                        delete_pdf(fname, item["coll_dir"])
                    except Exception:
                        pass
                    set_file_status(slug, fname, "failed", str(ex))
                finally:
                    with _status_lock:
                        pending_items.pop(item_id, None)
                    page.run_task(refresh_ui)
            except Exception as ex:
                print(f"Error in ingest_worker: {ex}\n{ex.__traceback__}")
            finally:
                ingest_queue.task_done()
    threading.Thread(target=ingest_worker, daemon=True).start()

    async def handle_remove_file(slug: str, fname: str):
        with _status_lock:
            busy = any(i["slug"] == slug and i["pdf_path"].name == fname and i["status"] in ("queued", "processing")
                         for i in pending_items.values())
        if busy:
            ingest_status.value = f"'{fname}' is still in the queue, try again when it's done."
            page.update()
            return

        await asyncio.to_thread(remove_file_from_collection, slug, fname)
        ingest_status.value = ""
        refresh_file_list()
        refresh_collection_list()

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
            if os.path.getsize(src) > MAX_PDF_BYTES:
                ingest_status.value = f"'{src.name}' is too large (> {MAX_PDF_BYTES / (1024*1024)} MB)"
                continue
            with _status_lock:
                if any(i["slug"] == slug and i["pdf_path"].name == src.name for i in pending_items.values()):
                    ingest_status.value = f"'{src.name}' is already queued or being processed"
                    continue
            if file_exists_in_collection(slug, src.name):
                #TO-DO: implement a warning for replacing an existing file in a collection on duplicate filename. Use AlertDialog or something similar to ask the user if they want to replace the existing file.
                ingest_status.value = f"'{src.name}' already exists in the collection, the old file will be replaced."
                await asyncio.to_thread(remove_file_from_collection, slug, src.name)
            dest = coll_dir / "source_pdfs" / src.name
            shutil.copy(src, dest)
            set_file_status(slug, src.name, "queued")
            item_id = uuid.uuid4().hex
            with _status_lock:
                pending_items[item_id] = {
                    "pdf_path": dest,
                    "coll_dir": coll_dir,
                    "status": "queued",
                    "slug": slug,
                }
            ingest_queue.put(item_id)
        refresh_file_list()
        refresh_collection_list()


    add_pdf_btn = ft.Button(
        "Add PDFs",
        icon=ft.Icons.UPLOAD_FILE,
        bgcolor="#111418",
        on_click=handle_pick_files,
    )

    def select_collection(slug: str):
        selected_slug["value"] = slug
        refresh_file_list()
        answer_text.value = ""
        sources_column.controls.clear()
        refresh_collection_list()
        set_file_section_title()

    # ---- Right panel: ask a question ----
    question_field = ft.TextField(label="Ask about this collection", expand=True, border_color=ft.Colors.GREY_600)
    answer_text = ft.Text(selectable=True, size=15)
    sources_column = ft.Column(spacing=8)
    loading_indicator = ft.ProgressRing(visible=False, width=18, height=18)

    async def handle_ask(e):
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

        question = question_field.value.strip()
        coll_dir = COLLECTIONS_DIR / slug
        model = selected_model["value"]

        loading_indicator.visible = True
        answer_text.value = ""
        sources_column.controls.clear()
        page.update()

        try:
            result = await asyncio.to_thread(
                query_collection, question, coll_dir, model=model
            )
            answer_text.value = result["answer"]
            sources_column.controls.clear()
            for i, s in enumerate(result.get("sources", []), start=1):
                heading = s.get("section_heading", "")
                if heading == "Unknown":
                    heading = ""
                else:
                    heading = f" ({heading})"
                sources_column.controls.append(
                    ft.Container(
                        content=ft.Column([
                            ft.Text(
                                f"{i}. {s.get('filename', 'Unknown')} — "
                                f"pg.{s.get('page_number', '?')}{heading}",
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

    file_section_title = ft.Text(f"Files", weight=ft.FontWeight.BOLD, size=16)

    def set_file_section_title():
        slug = selected_slug["value"]
        if slug:
            meta = load_metadata()
            name = meta[slug]["name"]
            file_section_title.value = f"Files for {name}"
        else:
            file_section_title.value = "Files"
        page.update()

    # ---- Layout ----
    left_panel = ft.Container(
        width=240,
        bgcolor="#282f39",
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
        bgcolor="#222830",
        padding=16,
        content=ft.Column([
            file_section_title,
            add_pdf_btn,
            ingest_status,
            ft.Divider(),
            file_list,
        ], expand=True),
    )

    right_panel = ft.Container(
        expand=True,
        bgcolor="#111418",
        padding=16,
        content=ft.Column([
            ft.Row([question_field, ft.Button("Ask", on_click=handle_ask, bgcolor="#222830"), loading_indicator]),
            ft.Divider(),
            ft.Text("Answer", weight=ft.FontWeight.BOLD, size=13, color=ft.Colors.GREY_600),
            answer_text,
            ft.Divider(),
            ft.Text("Sources", weight=ft.FontWeight.BOLD, size=13, color=ft.Colors.GREY_600),
            sources_column,
        ], scroll=ft.ScrollMode.AUTO, expand=True),
    )
    page.padding = 0
    page.bgcolor = "red"
    page.add(ft.Row([left_panel, middle_panel, right_panel], expand=True, spacing=0))
    refresh_collection_list()
    
recover_on_startup()
ft.run(main)