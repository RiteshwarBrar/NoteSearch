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

PRIMARY_BG_COLOR = "#122056" # Left Panel and Footer #1C2128 EEEFFD
SECONDARY_BG_COLOR = "#A6B9E3" # Right Panel #1e242b FAFAFD
TERTIARY_BG_COLOR = "#1D2752" # Middle Panel #20262e

PRIMARY_TEXT_COLOR = "#EEEFFD" #ft.Colors.GREY_600 EEEFFD
SECONDARY_TEXT_COLOR = "#122056" #ft.Colors.WHITE 122056
TERTIARY_TEXT_COLOR = ft.Colors.AMBER_400

PRIMARY_ACCENT_COLOR = "#FAFAFD" #ft.Colors.WHITE 122056
SECONDARY_ACCENT_COLOR = "#EEEFFD" #ft.Colors.GREY_600

ALERT_TEXT_COLOR = ft.Colors.RED_400
ALERT_ACCENT_COLOR = ft.Colors.RED_300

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
def main(page: ft.Page):
    page.title = "NoteSearch"
    page.window.width = 900
    page.window.height = 640
    page.padding = 0

    selected_slug = {"value": None}  # simple mutable holder for closures
    # ---- Footer: LLM Selection ----
        
    # Checked once at startup — a local HTTP call to Ollama, not the network.
    # If Ollama isn't running yet, this just comes back empty and every
    # option below is shown disabled rather than the app failing to launch.
    def make_pop_up(text: str) -> ft.Tooltip:
        return ft.Tooltip(
            message=text,
            padding=12,
            decoration=ft.BoxDecoration(
                border_radius=ft.BorderRadius.all(8),
                bgcolor=TERTIARY_BG_COLOR,
                border=ft.Border.all(1, PRIMARY_ACCENT_COLOR),
            ),
            text_style=ft.TextStyle(size=12, color=PRIMARY_TEXT_COLOR),
        )

    selected_model = {"value": None}

    model_dropdown = ft.Dropdown(
        label="Model",
        options=[],
        border_color=PRIMARY_ACCENT_COLOR,
        # height=30,
        width=220,
        text_size=12,
        label_style=ft.TextStyle(size=12, color=PRIMARY_TEXT_COLOR),
        dense=True,
        # content_padding=ft.Padding.symmetric(horizontal=10, vertical=4)
    )

    model_dropdown.on_change = lambda e: selected_model.update(value = e.control.value)

    model_warning_icon = ft.Icon(
            ft.Icons.WARNING_AMBER_ROUNDED,
            size=18,
            color=PRIMARY_ACCENT_COLOR,
            tooltip=make_pop_up("No model warnings"),
        )

    def set_model_warnings(message: str | None) -> None:
        if message:
            model_warning_icon.color = ALERT_ACCENT_COLOR
            model_warning_icon.tooltip = make_pop_up(message)
        else:
            model_warning_icon.color = PRIMARY_ACCENT_COLOR
            model_warning_icon.tooltip = make_pop_up("No model warnings")

    def build_model_list(installed) -> None:
        """Build/Rebuild the list of installed models while
        keeping the current selection if it's still installed."""
        tags = sorted(installed)
        model_dropdown.options = [ft.DropdownOption(key=name, text=name) for name in tags]
        current = selected_model["value"]
        if current not in tags:
            current = tags[0] if tags else None
        selected_model["value"] = current
        model_dropdown.value = current
        set_model_warnings(
            None if tags else
            "No models detected.\n Make sure Ollama is running, install a model with \n'ollama pull <model_name>'\n, then click refresh."
        )

    try:
        build_model_list(set(get_available_ollama_models()))
    except Exception as exc:
        build_model_list(set())
        set_model_warnings(f"Unable to retrieve installed models: {exc}")

    async def handle_refresh_model_list(e):
        refresh_models_btn.disabled = True
        page.update()
        try:
            installed = await asyncio.to_thread(lambda: set(get_available_ollama_models()))
            build_model_list(installed)
        except Exception as exc:
            set_model_warnings(f"Unable to retrieve installed models: {exc}")
        finally:
            refresh_models_btn.disabled = False
            page.update()

    def set_busy(busy: bool) -> None:
        generating["value"] = busy
        stop_requested["value"] = False
        question_field.disabled = busy
        ask_btn.visible = not busy
        stop_btn.visible = busy
        back_btn.disabled = busy
        model_dropdown.disabled = busy
        refresh_models_btn.disabled = busy
        refresh_collection_list()

    refresh_models_btn = ft.Container(
        content=ft.Icon(ft.Icons.REFRESH, size=18, color=PRIMARY_ACCENT_COLOR),
        tooltip=make_pop_up("Refresh model list"),
        on_click= handle_refresh_model_list,
        padding=ft.Padding.only(left=6),
    )

    model_info = ft.Icon(
        ft.Icons.INFO_OUTLINE,
        size = 18,
        color=PRIMARY_ACCENT_COLOR,
        tooltip=make_pop_up(
            "Install a model with:  ollama pull <model>\n"
            "Then refresh the list.\n\n"
            "Best choice (~8B, strongest at answering and citations):\n"
            "    ollama pull qwen3.5:4b\n\n"
            "Lite (~3B, for low-RAM machines):\n"
            "    ollama pull qwen3.5:2b"
        ),
    )

    model_row = ft.Row(
        [
            model_dropdown,
            refresh_models_btn,
            model_info,
            model_warning_icon,
        ],
        vertical_alignment=ft.CrossAxisAlignment.CENTER,
        # alignment=ft.MainAxisAlignment.END,
        spacing=6,
        expand=True
    )
    
    # ---- Left panel: collection list ----
    collection_list = ft.ListView(expand=True, spacing=4)
    collection_status = ft.Text("", size=12, color=ALERT_TEXT_COLOR)

    def refresh_collection_list():
        rows = []
        meta = load_metadata()
        for slug, info in meta.items():
            rows.append(
                ft.ListTile(
                    title=ft.Text(info["name"], size=14, color=PRIMARY_TEXT_COLOR),
                    subtitle=ft.Text(f"{len(info['files'])} file(s)", size=14, color=PRIMARY_TEXT_COLOR),
                    selected=(slug == selected_slug["value"]),
                    on_click=lambda e, s=slug: select_collection(s),
                    trailing=ft.IconButton(
                        icon=ft.Icons.DELETE_OUTLINE,
                        icon_size=16,
                        icon_color=ALERT_TEXT_COLOR,
                        disabled=generating["value"],
                        on_click=lambda e, s=slug: handle_delete(s),
                    ),
                )
            )
        collection_list.controls = rows
        page.update()

    def handle_delete(slug: str):
        if generating["value"]:
            return
        with _status_lock:
            busy = any(i["slug"] == slug for i in pending_items.values())
        if busy:
            collection_status.value = f"Cannot delete collection '{slug}' while files are being ingested."
            collection_warning.visible = True
            page.update()
            return
        collection_status.value = ""
        collection_warning.visible = False
        delete_collection(slug)
        if selected_slug["value"] == slug:
            selected_slug["value"] = None
            file_list.controls.clear()
            answer_text.value = ""
            sources_column.controls.clear()
        refresh_collection_list()
        set_file_section_title()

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

    new_collection_field = ft.TextField(
                        label="Collection Name",
                        expand=True,
                        height=42,
                        border_color=PRIMARY_ACCENT_COLOR,
                        text_size=14,
                        on_submit=handle_create,
                        label_style=ft.TextStyle(size=14, color=PRIMARY_TEXT_COLOR),
                    )
    create_coll_btn = ft.Button(
                        content=ft.Text(
                            "Create Collection",
                            size=14,
                            color=SECONDARY_TEXT_COLOR,
                            ),
                        style=ft.ButtonStyle(
                            shape=ft.RoundedRectangleBorder(radius=10),
                            bgcolor={
                                ft.ControlState.DEFAULT: SECONDARY_ACCENT_COLOR
                            }
                        ),
                        on_click=handle_create,
                        expand=True,
                    )
    
    # ---- Middle panel: files in the selected collection ----
    file_list = ft.ListView(expand=True, spacing=2)
    ingest_status = ft.Text("", italic=True, color=PRIMARY_TEXT_COLOR)
    ingestion_warning = ft.Container(visible=False, content=ingest_status)
    collection_warning = ft.Container(visible=False, content=collection_status)
    file_picker = ft.FilePicker()
    page.services.append(file_picker)

    ingest_queue = asyncio.Queue()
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
        colors = {"queued": PRIMARY_TEXT_COLOR, "processing": ft.Colors.AMBER_400,
              "done": ft.Colors.GREEN_400, "failed": ALERT_TEXT_COLOR}
        
        cancel_btn = ft.IconButton(
            icon=ft.Icons.CLOSE,
            icon_size=16,
            icon_color=PRIMARY_ACCENT_COLOR,
            tooltip="Remove from queue",
            on_click=lambda e, s=slug, f=fname: handle_cancel(s, f),
        )
        delete_btn = ft.IconButton(
            icon=ft.Icons.DELETE_OUTLINE,
            icon_size=16,
            icon_color=PRIMARY_ACCENT_COLOR,
            tooltip="Delete from collection",
            disabled=(status == "processing"),
            on_click=lambda e, s=slug, f=fname: page.run_task(handle_remove_file,s, f),
        )
        action_button = cancel_btn if status == "queued" else delete_btn

        status_text = ft.Text(status, color=colors.get(status), size=12, tooltip=info.get("error")) if status != "done" else ft.Icon(ft.Icons.CHECK, color=colors.get(status), size=16)

        row = ft.Row(
            [ft.Text(fname, expand=True, color=PRIMARY_TEXT_COLOR), status_text, action_button],
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        )
        return ft.Container(
            content=row,
            # bgcolor=SECONDARY_ACCENT_COLOR,
            border=ft.Border.all(1, PRIMARY_ACCENT_COLOR),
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

    async def ingest_worker():
        while True:
            item_id = await ingest_queue.get()
            try:
                with _status_lock:
                    item = pending_items.get(item_id)
                    if item is None or item["status"] != "queued":
                        continue
                    # check if collection exists in metadata, if not, remove from pending_items queued for that collection and continue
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
            except Exception as ex:
                traceback.print_exc()
            finally:
                ingest_queue.task_done()

    page.run_task(ingest_worker)

    async def handle_remove_file(slug: str, fname: str):
        with _status_lock:
            busy = any(i["slug"] == slug and i["pdf_path"].name == fname and i["status"] in ("queued", "processing")
                         for i in pending_items.values())
        if busy:
            ingest_status.value = f"'{fname}' is still in the queue, try again when it's done."
            ingestion_warning.visible = True
            page.update()
            return
        try:
            await asyncio.to_thread(remove_file_from_collection, slug, fname)
        except Exception as ex:
            ingest_status.value = f"Couldn't remove '{fname}': {ex}"
            ingestion_warning.visible = True
            page.update()
            return
        ingest_status.value = ""
        ingestion_warning.visible = False
        refresh_file_list()
        refresh_collection_list()

    async def handle_pick_files(e):
        ingestion_warning.visible = False
        slug = selected_slug["value"]
        if not slug:
            return
        files = await file_picker.pick_files(allow_multiple=True, allowed_extensions=["pdf"])
        if not files:
            return
        coll_dir = COLLECTIONS_DIR / slug

        for f in files:
            src = Path(f.path)
            if os.path.getsize(src) > MAX_PDF_BYTES:
                ingest_status.value = f"'{src.name}' is too large (> {MAX_PDF_BYTES / (1024*1024)} MB)"
                ingestion_warning.visible = True
                continue
            with _status_lock:
                if any(i["slug"] == slug and i["pdf_path"].name == src.name for i in pending_items.values()):
                    ingest_status.value = f"'{src.name}' is already queued or being processed"
                    ingestion_warning.visible = True
                    continue
            if file_exists_in_collection(slug, src.name):
                #TO-DO: implement a warning for replacing an existing file in a collection on duplicate filename. Use AlertDialog or something similar to ask the user if they want to replace the existing file.
                ingest_status.value = f"'{src.name}' already exists in the collection, the old file will be replaced."
                ingestion_warning.visible = True
                await asyncio.to_thread(remove_file_from_collection, slug, src.name)
            dest = coll_dir / "source_pdfs" / src.name
            await asyncio.to_thread(shutil.copy, src, dest)
            set_file_status(slug, src.name, "queued")
            item_id = uuid.uuid4().hex
            with _status_lock:
                pending_items[item_id] = {
                    "pdf_path": dest,
                    "coll_dir": coll_dir,
                    "status": "queued",
                    "slug": slug,
                }
            ingest_queue.put_nowait(item_id)
        refresh_file_list()
        refresh_collection_list()


    add_pdf_btn = ft.Row([
        ft.Button(
            "Add PDFs",
            icon=ft.Icons.UPLOAD_FILE,
            color=SECONDARY_TEXT_COLOR,
            style=ft.ButtonStyle(
                    shape=ft.RoundedRectangleBorder(radius=10),
                    bgcolor={
                        ft.ControlState.DEFAULT: SECONDARY_ACCENT_COLOR,
                        ft.ControlState.HOVERED: PRIMARY_ACCENT_COLOR,
                    },
            ),
            on_click=handle_pick_files,
        )
    ],
    alignment=ft.MainAxisAlignment.CENTER,
    )

    def select_collection(slug: str):
        if generating["value"]:
            return
        selected_slug["value"] = slug
        left_panel.visible = False
        middle_panel.visible = True
        answer_text.value = ""
        sources_column.controls.clear()
        ingest_status.value = ""
        ingestion_warning.visible = False
        collection_status.value = ""
        collection_warning.visible = False
        refresh_file_list()
        refresh_collection_list()
        set_file_section_title()

    def handle_back(e):
        middle_panel.visible = False
        left_panel.visible = True
        page.update()

    # ---- Right panel: ask a question ----

    async def render_sources(sources: list[dict]) -> None:
        """Helper for rendering cards for citations"""
        sources_column.controls.clear()
        cards=[]
        for i, s in enumerate(sources, start=1):
            heading = s.get("section_heading", "")
            heading = "" if heading in ("", "Unknown", None) else f" ({heading})"
            card = ft.Container(
                content=ft.Column([
                    ft.Text(f"{i}. {s.get('filename', 'Unknown')} — "
                            f"pg.{s.get('page_number', '?')}{heading}",
                            weight=ft.FontWeight.W_600),
                    ft.Text(s.get("snippet", ""), italic=True, size=13,
                            color=PRIMARY_TEXT_COLOR),
                ]),
                padding=8,
                border=ft.Border.only(left=ft.BorderSide(1, SECONDARY_ACCENT_COLOR)),
                opacity=0,
                animate_opacity=ft.Animation(400, ft.AnimationCurve.EASE_IN_OUT),
            )
            cards.append(card)
        sources_column.controls.extend(cards)
        page.update()                      # mount them while still invisible
        for card in cards:                 # staggered fade-in
            card.opacity = 1
            page.update()
            await asyncio.sleep(0.10)


    async def handle_ask(e):
        if generating["value"]:
            return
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

        set_busy(True)
        answer_text.value = ""
        sources_column.controls.clear()
        set_status(STATUS_SEARCHING)

        stream = query_collection(question, coll_dir, model=model, k=8)

        done = object()
        answer, last_flush, sources, stopped = "", 0.0, [], False
        first_token = True
        try:
            while True:
                event = await asyncio.to_thread(next, stream, done)
                if event is done:
                    break
                if stop_requested["value"]:
                    stopped = True
                    break
                if event["type"] == "token":
                    if first_token:
                        first_token = False
                        status_text.value = STATUS_WRITING
                    answer += event["text"]
                    now = time.monotonic()
                    if now - last_flush >= 0.01:     # ~20 UI updates/sec max
                        answer_text.value = answer + " ▌"
                        page.update()
                        last_flush = now
                else:
                    sources = event["sources"]
            if stopped:
                answer_text.value = (answer.strip() + "\n\n[Answer generation has been stopped]").strip()
            else:
                answer_text.value = answer.strip() or "The model returned an empty response."
                set_status(STATUS_CITATIONS)
                await render_sources(sources)            # only after the answer is complete
        except Exception as ex:
            answer_text.value = (answer + "\n\n" if answer else "") + f"Something went wrong: {ex}"
        finally:
            stream.close()
            set_busy(False)
            set_status(None)

    question_field = ft.TextField(label="Ask about this collection...", expand=True, border_color=SECONDARY_TEXT_COLOR, label_style=ft.TextStyle(size=14, color=SECONDARY_TEXT_COLOR), on_submit=handle_ask)
    answer_text = ft.Text(selectable=True, size=15)
    sources_column = ft.Column(spacing=8)
    generating = {"value": False}
    stop_requested = {"value": False}

    ask_btn = ft.Button(
        content=ft.Text(
            "Send",
            size=16,
            color=SECONDARY_TEXT_COLOR,
        ),
        style=ft.ButtonStyle(
            shape=ft.RoundedRectangleBorder(radius=10)
        ),
        tooltip="Ask question",
        bgcolor=SECONDARY_ACCENT_COLOR,
        on_click=handle_ask,
    )
    stop_btn = ft.IconButton(
        icon=ft.Icons.STOP,
        icon_size=16,
        width=32,
        height=32,
        icon_color=ALERT_ACCENT_COLOR,
        tooltip="Stop generating",
        bgcolor=SECONDARY_ACCENT_COLOR,
        style=ft.ButtonStyle(
            side=ft.BorderSide(width=1, color=ALERT_ACCENT_COLOR),
        ),
        visible=False,
        on_click=lambda e: stop_requested.update(value=True),
    )
    back_btn = ft.IconButton(icon=ft.Icons.ARROW_BACK,
                            tooltip="Back to collections panel",
                            icon_color=SECONDARY_ACCENT_COLOR,
                            on_click=handle_back)
    
    STATUS_SEARCHING = "Searching your documents..."
    STATUS_WRITING = "Formulating an answer..."
    STATUS_CITATIONS = "Putting together citations..."

    status_text = ft.Text(
        "",
        size=12,
        italic=True,
        color=SECONDARY_TEXT_COLOR,
    )

    status_pill = ft.Container(
        content=status_text,
        padding=ft.Padding.symmetric(horizontal=12, vertical=4),
        border_radius=20,
        bgcolor=SECONDARY_BG_COLOR,
        visible=False
    )

    def set_status(message: str | None) -> None:
        status_text.value = message or ""
        status_pill.visible = bool(message)
        page.update()
    
    file_section_title = ft.Text("Files", size=16, overflow=ft.TextOverflow.ELLIPSIS, max_lines=1, color=PRIMARY_TEXT_COLOR)
    chat_section_title = ft.Text("Chat", weight=ft.FontWeight.BOLD, size=16, overflow=ft.TextOverflow.ELLIPSIS, max_lines=1, color=SECONDARY_TEXT_COLOR)
    footer_selected_coll = ft.Text("Collection: Not selected", size=12, overflow=ft.TextOverflow.ELLIPSIS, max_lines=1, color=PRIMARY_TEXT_COLOR)

    def set_file_section_title():
        slug = selected_slug["value"]
        if slug:
            meta = load_metadata()
            name = meta[slug]["name"]
            file_section_title.value = f"Files for {name}"
            chat_section_title.value = f"Chat: {name}"
            footer_selected_coll.value = f"Collection: {name}"
        else:
            file_section_title.value = "Files"
            chat_section_title.value = "Chat"
            footer_selected_coll.value = "Collection: Not selected"
        page.update()

     # ---- Footer ----   
    footer_panel = ft.Container(
        bgcolor=PRIMARY_BG_COLOR,
        padding=ft.Padding.symmetric(horizontal=24, vertical=12),
        border=ft.Border.only(top=ft.BorderSide(1, SECONDARY_ACCENT_COLOR)),
        content=ft.Row(
                [model_row, footer_selected_coll],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
        )
    )

    # ---- Layout ----
    left_panel = ft.Container(
        width=240,
        bgcolor=PRIMARY_BG_COLOR,
        padding=12,
        border=ft.Border.only(right=ft.BorderSide(1, SECONDARY_ACCENT_COLOR)),
        content=ft.Column([
            ft.Column(
                controls=[
                    ft.Text("New Collection", size=16, color=PRIMARY_ACCENT_COLOR),
                    new_collection_field,
                    create_coll_btn,
                ],
                width=220,
                horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
            ),
            ft.Divider(),
            ft.Text("Your Collections", size=16, color=PRIMARY_TEXT_COLOR),
            collection_list,
            collection_warning,
        ], expand=True),
    )

    middle_panel = ft.Container(
        width=240,
        visible=False,
        bgcolor=TERTIARY_BG_COLOR,
        padding=12,
        border=ft.Border.only(right=ft.BorderSide(1, SECONDARY_ACCENT_COLOR)),
        content=ft.Column([
            ft.Row([
            back_btn,
            file_section_title
            ]),
            add_pdf_btn, #TO-DO Expand the button to fit width
            ingestion_warning,
            ft.Divider(),
            file_list,
        ], expand=True),
    )

    right_panel = ft.Container(
        expand=True,
        bgcolor=SECONDARY_BG_COLOR,
        padding=12,
        content=ft.Column([
            ft.Container(
                content=chat_section_title, #TO-DO: Make it stretch and fit the right panel
                border=ft.Border.only(bottom=ft.BorderSide(1, SECONDARY_ACCENT_COLOR)),
            ),
            ft.Row(
                [ft.Text("Answer", size=14, color=PRIMARY_TEXT_COLOR), status_pill],
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,       
            ),
            answer_text,
            ft.Divider(),
            ft.Text("Sources", size=14, color=PRIMARY_TEXT_COLOR),
            sources_column,
            ft.Row(
                height=42,
                vertical_alignment=ft.CrossAxisAlignment.STRETCH,
                controls=[question_field, ask_btn, stop_btn]),
        ], scroll=ft.ScrollMode.AUTO, expand=True),
    )
    page.padding = 0
    page.add(
        ft.Column(
            [
                ft.Row([left_panel, middle_panel, right_panel], expand=True, spacing=0),
                footer_panel
            ],
            expand=True,
            spacing=0,
        )
    )
    refresh_collection_list()
    
reconcile_on_startup()
ft.run(main)