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
import uuid
import asyncio
import traceback
import time

from loader import ingest_pdf, delete_pdf, query_collection, get_available_ollama_models #review last import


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

def reconcile_on_startup():
    with _meta_lock:
        try:
            meta = load_metadata()
        except (json.JSONDecodeError, OSError):
            meta = {}  # corrupt/unreadable index: rebuild from disk below

        # 1. Collections in JSON whose folder is gone -> drop
        for slug in list(meta):
            if not (COLLECTIONS_DIR / slug).is_dir():
                del meta[slug]

        # 2. Collection folders on disk that JSON doesn't know -> adopt
        for d in COLLECTIONS_DIR.iterdir():
            if d.is_dir() and d.name not in meta:
                meta[d.name] = {
                    "name": d.name,
                    "created": datetime.fromtimestamp(d.stat().st_ctime).isoformat(),
                    "files": {},
                }

        # 3. Reconcile files inside each collection
        for slug, info in meta.items():
            coll_dir = COLLECTIONS_DIR / slug
            pdf_dir = coll_dir / "source_pdfs"
            chroma_dir = coll_dir / "chroma_db"
            pdf_dir.mkdir(parents=True, exist_ok=True)
            chroma_dir.mkdir(parents=True, exist_ok=True)

            files = info.get("files", {})
            if isinstance(files, list):  # old format
                files = {n: {"status": "done"} for n in files}

            on_disk = {p.name for p in pdf_dir.iterdir()
                       if p.is_file() and p.suffix.lower() == ".pdf"}
            index_present = any(chroma_dir.iterdir())

            for fname in list(files):
                entry = files[fname]
                if fname not in on_disk:
                    del files[fname]          # PDF deleted -> drop entry
                elif entry.get("status") in ("queued", "processing"):
                    entry["status"], entry["error"] = "failed", "interrupted"
                elif entry.get("status") == "done" and not index_present:
                    entry["status"], entry["error"] = "failed", "index missing"

            for fname in on_disk - files.keys():   # PDF on disk, not in JSON
                files[fname] = {
                    "added": datetime.now().isoformat(),
                    "status": "failed",
                    "error": "not indexed",
                }

            info["files"] = files

        save_metadata(meta)

# ------------------------------- UI --------------------------------------
ACCENT, ACCENT_SOFT = "#2448C7", "#E6EBFB"
TEXT, MUTED = "#171A21", "#525968"
LINE, FIELD_LINE = "#DFE2E8", "#C9CED8"
PANEL, WHITE, DANGER = "#F3F4F7", "#FFFFFF", "#B3261E"


def main(page: ft.Page):
    page.title = "NoteSearch"
    page.window.width, page.window.height = 1100, 640
    page.window.min_width, page.window.min_height = 960, 640
    page.padding = 0
    page.bgcolor = WHITE
    page.theme_mode = ft.ThemeMode.LIGHT
    page.theme = ft.Theme(color_scheme_seed=ACCENT, font_family="Segoe UI")

    selected_slug = {"value": None}
    selected_model = {"value": None}
    generating = {"value": False}
    stop_requested = {"value": False}
    pending_items = {}
    ingest_queue = asyncio.Queue()
    _status_lock = threading.Lock()

    rounded = ft.RoundedRectangleBorder(radius=8)
    primary = ft.ButtonStyle(bgcolor=ACCENT, color=WHITE, shape=rounded)

    def heading(text, size=18, color=TEXT):
        return ft.Text(text, size=size, color=color, weight=ft.FontWeight.W_600,
                       max_lines=1, overflow=ft.TextOverflow.ELLIPSIS)

    def notice():
        return ft.Text("", size=12, color=DANGER, visible=False)

    def show(label, message=""):
        label.value, label.visible = message, bool(message)
        page.update()

    collection_warning, ingestion_warning = notice(), notice()

    # ---- Footer: model picker ----
    model_dropdown = ft.Dropdown(
        width=240, dense=True, text_size=13, options=[], hint_text="No model",
        border_color=FIELD_LINE, border_radius=8, filled=True, fill_color=WHITE,
        on_select=lambda e: selected_model.update(value=e.control.value),
    )
    model_warning = ft.Icon(ft.Icons.WARNING_AMBER_ROUNDED, size=18, color=DANGER, visible=False)

    def set_model_warning(message=None):
        model_warning.tooltip, model_warning.visible = message, bool(message)

    def build_model_list(installed):
        tags = sorted(installed)
        model_dropdown.options = [ft.DropdownOption(key=t, text=t) for t in tags]
        if selected_model["value"] not in tags:
            selected_model["value"] = tags[0] if tags else None
        model_dropdown.value = selected_model["value"]
        set_model_warning(None if tags else
            "No models detected. Start Ollama, run 'ollama pull <model>', then refresh.")

    try:
        build_model_list(get_available_ollama_models())
    except Exception as exc:
        set_model_warning(f"Unable to retrieve installed models: {exc}")

    async def handle_refresh_models(e):
        refresh_btn.disabled = True
        page.update()
        try:
            build_model_list(await asyncio.to_thread(get_available_ollama_models))
        except Exception as exc:
            set_model_warning(f"Unable to retrieve installed models: {exc}")
        finally:
            refresh_btn.disabled = False
            page.update()

    refresh_btn = ft.IconButton(ft.Icons.REFRESH, icon_size=18, icon_color=MUTED,
                                tooltip="Refresh model list", on_click=handle_refresh_models)
    model_info = ft.Icon(ft.Icons.INFO_OUTLINE, size=18, color=MUTED, tooltip=(
        "Install a model with: ollama pull <model>, then refresh.\n"
        "Best option: qwen3.5:4b\nLow-RAM choice: qwen3.5:2b"))

    # ---- Collections ----
    collection_list = ft.ListView(expand=True, spacing=6)

    def refresh_collection_list():
        collection_list.controls = [
            ft.Container(
                border_radius=8, padding=ft.Padding.only(left=12, right=4),
                bgcolor=ACCENT_SOFT if slug == selected_slug["value"] else WHITE,
                border=ft.Border.all(1, ACCENT if slug == selected_slug["value"] else LINE),
                on_click=lambda e, s=slug: select_collection(s),
                content=ft.Row([
                    ft.Column([
                        ft.Text(info["name"], color=TEXT, weight=ft.FontWeight.W_500),
                        ft.Text(f"{len(info['files'])} file(s)", size=12, color=MUTED),
                    ], spacing=0, expand=True),
                    ft.IconButton(ft.Icons.DELETE_OUTLINE, icon_size=16, icon_color=MUTED,
                                  tooltip="Delete collection", disabled=generating["value"],
                                  on_click=lambda e, s=slug: handle_delete(s)),
                ]),
            )
            for slug, info in load_metadata().items()
        ]
        page.update()

    def set_titles():
        slug = selected_slug["value"]
        name = load_metadata()[slug]["name"] if slug else None
        files_title.value = f"Files for {name}" if name else "Files"
        chat_title.value = f"Chat · {name}" if name else "Chat"
        footer_collection.value = f"Collection: {name or 'Not selected'}"
        page.update()

    def clear_chat():
        question_bubble.visible = False
        answer_text.value = ""
        sources_row.controls.clear()

    def handle_create(e):
        name = (name_field.value or "").strip()
        if not name:
            return
        if not create_collection(name):
            name_field.error = "A collection with that name already exists"
        else:
            name_field.value, name_field.error = "", None
        refresh_collection_list()

    def handle_delete(slug):
        if generating["value"]:
            return
        with _status_lock:
            busy = any(i["slug"] == slug for i in pending_items.values())
        if busy:
            show(collection_warning, "Wait for ingestion to finish before deleting this collection.")
            return
        show(collection_warning)
        delete_collection(slug)
        if selected_slug["value"] == slug:
            selected_slug["value"] = None
            clear_chat()
        refresh_collection_list()
        set_titles()

    def select_collection(slug):
        if generating["value"]:
            return
        selected_slug["value"] = slug
        collections_view.visible, files_view.visible = False, True
        clear_chat()
        show(ingestion_warning)
        show(collection_warning)
        refresh_file_list()
        refresh_collection_list()
        set_titles()

    def handle_back(e):
        collections_view.visible, files_view.visible = True, False
        page.update()

    # ---- Files ----
    file_list = ft.ListView(expand=True, spacing=6)
    file_picker = ft.FilePicker()
    page.services.append(file_picker)

    def handle_cancel(slug, fname):
        with _status_lock:
            target = next((k for k, i in pending_items.items() if i["slug"] == slug
                           and i["pdf_path"].name == fname and i["status"] == "queued"), None)
            if target is None:
                return
            pending_items.pop(target)
        (COLLECTIONS_DIR / slug / "source_pdfs" / fname).unlink(missing_ok=True)
        with _meta_lock:
            meta = load_metadata()
            meta.get(slug, {}).get("files", {}).pop(fname, None)
            save_metadata(meta)
        refresh_file_list()
        refresh_collection_list()

    async def handle_remove_file(slug, fname):
        with _status_lock:
            busy = any(i["slug"] == slug and i["pdf_path"].name == fname
                       for i in pending_items.values())
        if busy:
            show(ingestion_warning, f"'{fname}' is still being processed. Try again when it's done.")
            return
        try:
            await asyncio.to_thread(remove_file_from_collection, slug, fname)
        except Exception as ex:
            show(ingestion_warning, f"Couldn't remove '{fname}': {ex}")
            return
        show(ingestion_warning)
        refresh_file_list()
        refresh_collection_list()

    def make_file_row(slug, fname, info):
        status = info.get("status", "failed")
        if status == "done":
            badge = ft.Icon(ft.Icons.CHECK, size=16, color="#1B7F43")
        else:
            badge = ft.Text(status, size=12, tooltip=info.get("error"),
                            color=DANGER if status == "failed" else MUTED)
        if status == "queued":
            action = ft.IconButton(ft.Icons.CLOSE, icon_size=16, tooltip="Remove from queue",
                                   on_click=lambda e: handle_cancel(slug, fname))
        else:
            action = ft.IconButton(
                ft.Icons.DELETE_OUTLINE, icon_size=16, tooltip="Delete from collection",
                disabled=status == "processing",
                on_click=lambda e: page.run_task(handle_remove_file, slug, fname))
        return ft.Container(
            bgcolor=WHITE, border=ft.Border.all(1, LINE), border_radius=8,
            padding=ft.Padding.only(left=12, right=4),
            content=ft.Row([ft.Text(fname, expand=True, size=13, color=TEXT), badge, action]))

    def refresh_file_list():
        slug = selected_slug["value"]
        files = load_metadata().get(slug, {}).get("files", {}) if slug else {}
        file_list.controls = [make_file_row(slug, f, i) for f, i in files.items()]
        page.update()

    async def ingest_worker():
        while True:
            item_id = await ingest_queue.get()
            try:
                with _status_lock:
                    item = pending_items.get(item_id)
                    if item is None or item["status"] != "queued":
                        continue
                    if item["slug"] not in load_metadata():
                        pending_items.pop(item_id, None)
                        continue
                    item["status"] = "processing"
                slug, fname = item["slug"], item["pdf_path"].name
                set_file_status(slug, fname, "processing")
                refresh_file_list()
                try:
                    await asyncio.to_thread(ingest_pdf, item["pdf_path"], item["coll_dir"])
                    set_file_status(slug, fname, "done")
                except Exception as ex:
                    try:
                        await asyncio.to_thread(delete_pdf, fname, item["coll_dir"])
                    except Exception:
                        pass
                    set_file_status(slug, fname, "failed", str(ex))
                finally:
                    with _status_lock:
                        pending_items.pop(item_id, None)
                    refresh_file_list()
                    refresh_collection_list()
            except Exception:
                traceback.print_exc()
            finally:
                ingest_queue.task_done()

    page.run_task(ingest_worker)

    async def handle_pick_files(e):
        show(ingestion_warning)
        slug = selected_slug["value"]
        if not slug:
            return
        files = await file_picker.pick_files(allow_multiple=True, allowed_extensions=["pdf"])
        coll_dir = COLLECTIONS_DIR / slug
        for f in files or []:
            src = Path(f.path)
            if os.path.getsize(src) > MAX_PDF_BYTES:
                show(ingestion_warning, f"'{src.name}' is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
                continue
            with _status_lock:
                queued = any(i["slug"] == slug and i["pdf_path"].name == src.name
                             for i in pending_items.values())
            if queued:
                show(ingestion_warning, f"'{src.name}' is already queued or being processed")
                continue
            if file_exists_in_collection(slug, src.name):
                # TO-DO: ask before replacing
                show(ingestion_warning, f"'{src.name}' already exists, the old file will be replaced.")
                await asyncio.to_thread(remove_file_from_collection, slug, src.name)
            dest = coll_dir / "source_pdfs" / src.name
            await asyncio.to_thread(shutil.copy, src, dest)
            set_file_status(slug, src.name, "queued")
            item_id = uuid.uuid4().hex
            with _status_lock:
                pending_items[item_id] = {"pdf_path": dest, "coll_dir": coll_dir,
                                          "status": "queued", "slug": slug}
            ingest_queue.put_nowait(item_id)
        refresh_file_list()
        refresh_collection_list()

    # ---- Chat ----
    question_text = ft.Text(selectable=True, color=TEXT)
    question_bubble = ft.Row(
        [ft.Container(question_text, bgcolor=ACCENT_SOFT, border_radius=16,
                      padding=ft.Padding.symmetric(horizontal=16, vertical=10), width=520)],
        alignment=ft.MainAxisAlignment.END, visible=False)
    answer_text = ft.Text(selectable=True, size=15, color=TEXT)
    sources_row = ft.Row(wrap=True, spacing=8, run_spacing=8)
    status_text = ft.Text(size=12, italic=True, color=MUTED, visible=False)

    def render_sources(sources):
        sources_row.controls = [
            ft.Container(
                border=ft.Border.all(1, FIELD_LINE), border_radius=20,
                padding=ft.Padding.symmetric(horizontal=10, vertical=4),
                tooltip=" ".join(filter(None, [
                    s.get("section_heading") if s.get("section_heading") != "Unknown" else None,
                    s.get("snippet")])) or None,
                content=ft.Text(f"({s.get('filename', 'Unknown')}, page {s.get('page_number', '?')})",
                                size=12, color=MUTED))
            for s in sources
        ]

    def set_busy(busy):
        generating["value"], stop_requested["value"] = busy, False
        ask_btn.visible, stop_btn.visible = not busy, busy
        for c in (question_field, back_btn, model_dropdown, refresh_btn):
            c.disabled = busy
        refresh_collection_list()

    async def handle_ask(e):
        if generating["value"]:
            return
        slug = selected_slug["value"]
        question = (question_field.value or "").strip()
        problem = ("Select a collection first." if not slug else
                   "Please enter a question." if not question else
                   "No LLM model selected." if not selected_model["value"] else None)
        if problem:
            clear_chat()
            answer_text.value = problem
            page.update()
            return

        clear_chat()
        question_text.value, question_bubble.visible = question, True
        question_field.value = ""
        set_busy(True)
        show(status_text, "Searching your documents...")

        answer, last_flush, sources, stopped, stream = "", 0.0, [], False, None
        done = object()
        try:
            stream = query_collection(question, COLLECTIONS_DIR / slug,
                                      model=selected_model["value"], k=8)
            while True:
                event = await asyncio.to_thread(next, stream, done)
                if event is done:
                    break
                if stop_requested["value"]:
                    stopped = True
                    break
                if event["type"] == "token":
                    status_text.value = "Formulating an answer..."
                    answer += event["text"]
                    now = time.monotonic()
                    if now - last_flush >= 0.05:
                        answer_text.value, last_flush = answer + " ▌", now
                        page.update()
                else:
                    sources = event["sources"]
            if stopped:
                answer_text.value = (answer.strip() + "\n\n[Answer generation has been stopped]").strip()
            else:
                answer_text.value = answer.strip() or "The model returned an empty response."
                render_sources(sources)
        except Exception as ex:
            answer_text.value = (answer + "\n\n" if answer else "") + f"Something went wrong: {ex}"
        finally:
            if stream:
                stream.close()
            set_busy(False)
            show(status_text)

    # ---- Controls ----
    name_field = ft.TextField(label="Collection name", on_submit=handle_create, filled=True,
                              fill_color=WHITE, border_color=FIELD_LINE, border_radius=8)
    question_field = ft.TextField(hint_text="Ask about this collection…", expand=True,
                                  on_submit=handle_ask, border_color=FIELD_LINE, border_radius=8)
    ask_btn = ft.Button("Send", style=primary, height=48, on_click=handle_ask)
    stop_btn = ft.Button("Stop", icon=ft.Icons.STOP, height=48, visible=False,
                         style=ft.ButtonStyle(color=DANGER, shape=rounded),
                         on_click=lambda e: stop_requested.update(value=True))
    back_btn = ft.IconButton(ft.Icons.ARROW_BACK, tooltip="Back to collections",
                             on_click=handle_back)
    files_title = heading("Files", 16)
    files_title.expand = True
    chat_title = heading("Chat", 14)
    footer_collection = ft.Text("Collection: Not selected", size=13, color=MUTED)

    # ---- Layout ----
    collections_view = ft.Column([
        heading("New collection"),
        name_field,
        ft.Button("Create collection", style=primary, height=44, on_click=handle_create),
        ft.Container(heading("Your collections", 13, MUTED), padding=ft.Padding.only(top=12)),
        collection_list,
        collection_warning,
    ], spacing=16, expand=True, horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    files_view = ft.Column([
        ft.Row([back_btn, files_title]),
        ft.Button("Add PDFs", icon=ft.Icons.UPLOAD_FILE, style=primary, height=44,
                  on_click=handle_pick_files),
        ingestion_warning,
        file_list,
    ], spacing=16, expand=True, visible=False,
        horizontal_alignment=ft.CrossAxisAlignment.STRETCH)

    left_panel = ft.Container(
        width=300, bgcolor=PANEL, padding=24,
        border=ft.Border.only(right=ft.BorderSide(1, LINE)),
        content=ft.Column([collections_view, files_view], expand=True,
                          horizontal_alignment=ft.CrossAxisAlignment.STRETCH))

    def centered(content, **kwargs):
        """Keep chat content in a 760px column."""
        return ft.Row([ft.Container(content, width=760, **kwargs)],
                      alignment=ft.MainAxisAlignment.CENTER)

    messages = ft.Column(
        [centered(ft.Column([question_bubble, status_text, answer_text, sources_row],
                            spacing=20, horizontal_alignment=ft.CrossAxisAlignment.STRETCH),
                  padding=24)],
        expand=True, scroll=ft.ScrollMode.AUTO, auto_scroll=True)

    main_panel = ft.Container(expand=True, content=ft.Column([
        ft.Container(chat_title, padding=ft.Padding.symmetric(horizontal=24, vertical=16),
                     border=ft.Border.only(bottom=ft.BorderSide(1, LINE))),
        messages,
        centered(ft.Row([question_field, ask_btn, stop_btn]),
                 padding=ft.Padding.only(left=24, right=24, top=16, bottom=24)),
    ], spacing=0, horizontal_alignment=ft.CrossAxisAlignment.STRETCH))

    footer = ft.Container(
        bgcolor=PANEL, padding=ft.Padding.symmetric(horizontal=24, vertical=8),
        border=ft.Border.only(top=ft.BorderSide(1, LINE)),
        content=ft.Row([
            ft.Row([ft.Text("Model", color=TEXT, weight=ft.FontWeight.W_500),
                    model_dropdown, refresh_btn, model_info, model_warning]),
            footer_collection,
        ], alignment=ft.MainAxisAlignment.SPACE_BETWEEN))

    page.add(ft.Column([
        ft.Row([left_panel, main_panel], expand=True, spacing=0,
               vertical_alignment=ft.CrossAxisAlignment.STRETCH),
        footer,
    ], expand=True, spacing=0))
    refresh_collection_list()


reconcile_on_startup()
ft.run(main)