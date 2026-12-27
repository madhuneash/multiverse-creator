"""Multiverse Creator: Streamlit front end. All logic lives in src/."""
from __future__ import annotations

import re

import pandas as pd
import streamlit as st

from src.config import get_settings
from src.export.exporters import to_epub, to_markdown
from src.generation.engine import generate_novel
from src.ingestion.pipeline import ingest_pdf, ingest_url, process_book, rebuild_bible
from src.llm import LLMOutputError, LLMUnavailable, discover_model
from src.models import BookMeta, CustomCharacter, MasterOutline, PlanRequest
from src.planning.arc_compressor import density_for, split_acts
from src.planning.architect import create_outline, find_protagonist
from src.rag_agent.agent import ask
from src.services import Services, create_services

st.set_page_config(page_title="Multiverse Creator", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Opening your library...")
def services() -> Services:
    return create_services()


try:
    svc = services()
except RuntimeError as e:
    st.error(str(e))
    st.stop()


# --- Shared pieces --------------------------------------------------------------------------
@st.fragment(run_every=2 if svc.jobs.busy else None)
def job_panel() -> None:
    """Live progress of the background job, visible from every tab."""
    job = svc.jobs.job
    if job is None:
        return
    if job.running:
        st.session_state.job_seen = False
        with st.container(border=True):
            st.markdown(f"**{job.label}**")
            st.progress(job.progress, text=job.message)
            if job.kind == "novel":
                if job.stop.is_set():
                    st.caption("Pausing once this chapter is saved.")
                elif st.button("Pause after this chapter"):
                    job.stop.set()
                    st.rerun(scope="fragment")
            if job.history:
                with st.expander("Activity"):
                    st.text("\n".join(reversed(job.history)))
        return
    if not st.session_state.get("job_seen", True):  # just finished: refresh the whole page once
        st.session_state.job_seen = True
        st.rerun()
    if job.status == "failed":
        hint = {
            "ingest": " Finished stages are kept; use Resume in the Library.",
            "novel": " Saved chapters are kept; press Resume to continue.",
        }.get(job.kind, "")
        st.error(f"{job.label} failed: {job.error}{hint}")
    else:
        st.success(f"{job.label}: {job.message}")


def start(kind: str, label: str, fn) -> None:
    if svc.jobs.start(kind, label, fn):
        st.session_state.job_seen = False
        st.rerun()
    st.warning("Another task is still running. Wait for it to finish first.")


def model_sidebar() -> None:
    s = get_settings()
    with st.sidebar:
        st.header("Local model")
        refresh = st.button("Detect again")
        try:
            m = discover_model(refresh=refresh)
            st.success(m.base_name)
            st.caption(f"{m.how} · {m.server} · {s.num_ctx:,}-token context")
            if m.name != m.base_name:
                st.caption(f"Using the alias `{m.name}` so Ollama applies NUM_CTX.")
            if m.warning:
                st.warning(m.warning)
        except LLMUnavailable as e:
            st.error(str(e))
        st.caption(f"Endpoint: {s.base_url}\n\nEmbeddings: {s.embedding_model} (CPU)\n\nReranker: {s.reranker_model} (CPU)")


# --- Tab 1: Library -------------------------------------------------------------------------
def show_bible(book: BookMeta) -> None:
    bible = svc.library.bible(book.book_id)
    if not bible:
        return
    st.markdown(f"**Synopsis.** {bible.synopsis}")
    st.markdown(f"**Setting.** {bible.setting}")
    left, right = st.columns(2)
    left.markdown("**Core themes**\n" + "\n".join(f"- {t}" for t in bible.core_themes))
    right.markdown("**World rules**\n" + "\n".join(f"- {r}" for r in bible.world_rules))
    g = bible.prose_style_guide
    st.markdown(f"**Prose style.** {g.tone} {g.pacing} {g.vocabulary} {g.point_of_view}")
    for e in g.exemplars:
        st.caption(f"“{e}”")
    st.markdown("**Major characters**")
    st.dataframe(pd.DataFrame([{
        "Name": c.name, "Role": c.role, "Motivation": c.core_motivation, "Abilities": ", ".join(c.abilities),
        "Flaws": ", ".join(c.flaws), "Quotes": " / ".join(c.signature_quotes),
    } for c in bible.major_characters]), hide_index=True, width="stretch")
    graph = svc.library.graph(book.book_id)
    st.markdown(f"**Knowledge graph**: {graph.number_of_nodes()} entities, {graph.number_of_edges()} relationships")
    rows = [{"Entity": graph.nodes[a]["name"], "Relationship": r, "Related to": graph.nodes[b]["name"],
             "Chapters": ", ".join(map(str, d["chapters"]))} for a, b, r, d in graph.edges(keys=True, data=True)]
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=240)
    st.download_button("Download Story Bible (JSON)", bible.model_dump_json(indent=2),
                       f"{book.book_id}-bible.json", key=f"dl-{book.book_id}")


def library_tab() -> None:
    pdf_col, url_col = st.columns(2)
    with pdf_col, st.form("pdf", clear_on_submit=True):
        st.subheader("Add PDFs")
        files = st.file_uploader("PDF books", type="pdf", accept_multiple_files=True)
        title = st.text_input("Title (optional, single file only)", key="pdf_title")
        if st.form_submit_button("Ingest PDFs", type="primary"):
            if not files:
                st.warning("Choose at least one PDF first.")
            else:
                folder = get_settings().data_dir / "uploads"
                folder.mkdir(parents=True, exist_ok=True)
                paths = []
                for f in files:
                    path = folder / (re.sub(r"[^\w. -]", "_", f.name).strip(". ") or "upload.pdf")
                    path.write_bytes(f.getbuffer())
                    paths.append(path)
                name = title if len(paths) == 1 else ""

                def run(job):
                    failures = []
                    for i, p in enumerate(paths):
                        try:
                            ingest_pdf(p, name, svc.library, svc.store,
                                       lambda f, m, i=i: job.update((i + f) / len(paths), m))
                        except LLMUnavailable:
                            raise
                        except Exception as e:  # one bad file must not block the others
                            failures.append(f"{p.name}: {e}")
                    if failures:
                        raise RuntimeError("; ".join(failures))
                start("ingest", f"Ingesting {len(paths)} PDF(s)", run)
    with url_col, st.form("url", clear_on_submit=True):
        st.subheader("Add a web book")
        url = st.text_input("URL", placeholder="https://")
        mode = st.radio("Page type", ["auto", "single", "index"], horizontal=True, format_func={
            "auto": "Detect", "single": "Whole book on one page", "index": "Chapter index"}.get)
        url_title = st.text_input("Title (optional)", key="url_title")
        if st.form_submit_button("Scrape and ingest", type="primary"):
            if not url.strip().startswith(("http://", "https://")):
                st.warning("Enter a full URL starting with http:// or https://.")
            else:
                start("ingest", "Ingesting web book",
                      lambda job: ingest_url(url.strip(), url_title, mode, svc.library, svc.store, job.update))

    st.subheader("Library")
    books = svc.library.list_books()
    if not books:
        st.info("Your library is empty. Add a PDF or a web book above.")
    for b in books:
        ready = b.vectors_ready and b.bible_ready
        state = "ready" if ready else "Q&A ready, Story Bible incomplete" if b.vectors_ready else "incomplete"
        with st.expander(f"{b.label} ({b.num_chapters} chapters, {b.num_chunks} chunks) · {state}"):
            st.caption(f"Source: {b.source}")
            c1, c2, c3 = st.columns([1, 1, 2])
            busy = svc.jobs.busy
            if not ready:
                if c1.button("Resume", key=f"resume-{b.book_id}", type="primary", disabled=busy):
                    start("ingest", f"Processing {b.title}",
                          lambda job, b=b: process_book(b, svc.library, svc.store, job.update))
            elif c1.button("Rebuild Story Bible", key=f"rebuild-{b.book_id}", disabled=busy):
                start("ingest", f"Rebuilding {b.title}",
                      lambda job, b=b: rebuild_bible(b, svc.library, svc.store, job.update))
            sure = c3.checkbox("I want to delete this book", key=f"sure-{b.book_id}")
            if c2.button("Delete", key=f"del-{b.book_id}", disabled=busy or not sure):
                svc.delete_book(b.book_id)
                st.rerun()
            show_bible(b)


# --- Tab 2: Q&A -----------------------------------------------------------------------------
def show_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)} passages)"):
        for s in sources:
            st.markdown(f"**{s['citation']}**")
            st.text(s["text"])


def qa_tab() -> None:
    books = [b for b in svc.library.list_books() if b.vectors_ready]
    if not books:
        st.info("Ingest a book first, then ask about its lore, characters or exact passages.")
        return
    st.markdown("**Search in**")
    cols = st.columns(min(4, len(books)))
    chosen = [b.book_id for i, b in enumerate(books)
              if cols[i % len(cols)].checkbox(b.label, value=True, key=f"qa-{b.book_id}")]
    chat = st.session_state.setdefault("chat", [])
    if chat and st.button("Clear conversation"):
        chat.clear()
        st.rerun()
    for m in chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("note"):
                st.caption(m["note"])
            show_sources(m.get("sources", []))
    question = st.chat_input("Ask about lore, compare characters, or request a passage")
    if not question:
        return
    if not chosen:
        st.warning("Select at least one book to search.")
        return
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"), st.spinner("Searching your books..."):
        try:
            r = ask(svc.retriever, question, chosen, [(m["role"], m["content"]) for m in chat])
        except (LLMUnavailable, LLMOutputError) as e:
            st.error(str(e))
            return
    note = ""
    if r.removed_citations:
        note = f"Removed {len(r.removed_citations)} citation(s) that did not match a retrieved passage. Check nearby claims."
    chat.append({"role": "user", "content": question})
    chat.append({"role": "assistant", "content": r.answer, "note": note,
                 "sources": [{"citation": p.citation, "text": p.text} for p in r.passages]})
    st.rerun()


# --- Tab 3: Studio --------------------------------------------------------------------------
def plan_form(books: list[BookMeta]) -> None:
    by_id = {b.book_id: b for b in books}
    label = lambda i: by_id[i].label  # noqa: E731
    c1, c2 = st.columns(2)
    main = c1.selectbox("Main Book (world, themes, rules and prose style)", list(by_id), format_func=label)
    guests = c2.multiselect("Guest Books (characters)", [i for i in by_id if i != main], format_func=label)
    c1, c2 = st.columns(2)
    trajectory = c1.radio("Trajectory", ["positive_heroic", "dark_antiheroic"], horizontal=True, format_func={
        "positive_heroic": "Positive / Heroic", "dark_antiheroic": "Dark / Anti-Heroic"}.get)
    n = c2.slider("Target chapters", 5, 60, 25)
    density, subplots, _, per_guest = density_for(n)
    c2.caption("Acts: {} / {} / {} chapters".format(*split_acts(n)) + f" · {density} pacing · up to {subplots} "
               f"subplot(s) · {per_guest} lead character(s) per guest book")
    directive = st.text_area(
        "Custom directive (optional)",
        placeholder="From Book 1, add a magical system dashboard power to the MC with unlimited storage space",
        help="'Book 1' means the number shown in your Library.")

    custom = None
    enabled = st.toggle("Inject Custom Character (Optional)")
    if enabled:
        with st.expander("Custom character", expanded=True):
            name = st.text_input("Name")
            custom = CustomCharacter.model_construct(
                name=name.strip(), origin_backstory=st.text_area("Origin and backstory"),
                personality=st.text_input("Personality"), powers=st.text_input("Powers"), goal=st.text_input("Goal"))

    main_bible = svc.library.bible(main)
    names = [c.name for c in main_bible.major_characters]
    if not names:
        st.error("This book has no extracted characters. Rebuild its Story Bible in the Library.")
        return
    lead = find_protagonist(main_bible).name
    c1, c2 = st.columns(2)
    options = names + ([custom.name] if custom and custom.name else [])
    mc = c1.selectbox("Protagonist (MC)", options, index=options.index(lead))
    guest_names = [c.name for g in guests for c in svc.library.bible(g).major_characters]
    picked = c2.multiselect("Guest characters (blank = most important)", list(dict.fromkeys(guest_names)))

    if st.button("Create Master Outline", type="primary", disabled=svc.jobs.busy):
        if enabled and not custom.name:
            st.warning("Give your custom character a name, or turn the option off.")
            return
        req = PlanRequest(
            main_book_id=main, guest_book_ids=guests, trajectory=trajectory, target_chapters=n,
            custom_directive=directive, custom_character_enabled=enabled,
            custom_character=custom, mc_name=mc, guest_character_names=picked)
        start("outline", "Planning the novel",
              lambda job: svc.projects.create(create_outline(req, svc.retriever, svc.library, job.update)))


def _lines(text: object) -> list[str]:
    return [x.strip() for x in str(text or "").split("\n") if x.strip()]


def outline_editor(pid: str, outline: MasterOutline, done: int) -> None:
    for w in outline.warnings:
        st.warning(w)
    locked = svc.jobs.busy
    with st.form(f"outline-{pid}"):
        title = st.text_input("Title", outline.title)
        premise = st.text_area("Premise", outline.premise, height=120)
        c1, c2 = st.columns(2)
        conflict = c1.text_area("Central conflict", outline.central_conflict)
        ending = c2.text_area("Ending", outline.ending)
        rules = st.text_area("World rules (one per line)", "\n".join(outline.world_rules), height=160)
        st.markdown("**Chapter beat sheet** (double-click a cell to edit; one beat per line)")
        if done:
            st.caption(f"Chapters 1-{done} are written. Edits to them have no effect unless you rewind.")
        frame = pd.DataFrame([{
            "Ch": b.chapter_num, "Act": b.act, "Phase": b.phase, "Title": b.title, "Purpose": b.purpose,
            "Beats": "\n".join(b.scene_beats), "Characters": ", ".join(b.characters_present),
            "Power": b.power_beat, "Hook": b.ending_hook,
        } for b in outline.chapter_beat_sheet])
        edited = st.data_editor(frame, hide_index=True, width="stretch", num_rows="fixed",
                                disabled=["Ch", "Act", "Phase"], key=f"beats-{pid}")
        if st.form_submit_button("Save outline", disabled=locked):
            unknown: set[str] = set()
            for b, row in zip(outline.chapter_beat_sheet, edited.to_dict("records")):
                b.title, b.purpose = str(row["Title"] or b.title), str(row["Purpose"] or "")
                b.scene_beats = _lines(row["Beats"]) or b.scene_beats
                people = [x.strip() for x in str(row["Characters"] or "").split(",") if x.strip()]
                unknown |= {p for p in people if not outline.character(p)}
                b.characters_present = [outline.character(p).name for p in people if outline.character(p)] or b.characters_present
                b.power_beat, b.ending_hook = str(row["Power"] or ""), str(row["Hook"] or "")
            outline.title, outline.premise = title.strip() or outline.title, premise
            outline.central_conflict, outline.ending, outline.world_rules = conflict, ending, _lines(rules)
            svc.projects.save_outline(pid, outline)
            if unknown:
                st.warning(f"Saved. Ignored names that are not in the cast: {', '.join(sorted(unknown))}.")
            else:
                st.success("Outline saved.")

    with st.expander("Cast, collision matrix and grafted powers"):
        st.dataframe(pd.DataFrame([{
            "Name": c.name, "From": "You" if c.is_custom else c.source_book_title, "Role": c.role,
            "Motivation": c.core_motivation, "Abilities": ", ".join(c.abilities)} for c in outline.cast]),
            hide_index=True, width="stretch")
        if outline.collision_matrix:
            st.dataframe(pd.DataFrame([e.model_dump() for e in outline.collision_matrix]), hide_index=True, width="stretch")
        for p in outline.grafted_powers:
            st.markdown(f"**{p.name}** → {p.bound_to} "
                        + (f"(grounded in {', '.join(p.citations)})" if p.grounded else "(from your description only)"))
            st.text(p.render())


def studio_tab() -> None:
    books = [b for b in svc.library.list_books() if b.vectors_ready and b.bible_ready]
    projects = svc.projects.list_projects()
    if not books and not projects:
        st.info("The studio needs at least one book with a finished Story Bible. Add one in the Library tab.")
        return
    if books:
        with st.expander("New novel", expanded=not projects):
            plan_form(books)
    if not projects:
        return
    job = svc.jobs.job
    if job and job.kind == "outline" and job.status == "done" and st.session_state.get("opened") != job.result:
        st.session_state.opened = st.session_state.project = job.result  # open the new outline once
    if st.session_state.get("project") not in projects:
        st.session_state.pop("project", None)
    pid = st.selectbox("Novel", projects, key="project")
    outline = svc.projects.load_outline(pid)
    done, total = svc.projects.completed(pid), outline.target_chapters
    st.subheader(outline.title)
    st.caption(f"{outline.main_book_title} · {outline.trajectory.replace('_', ' / ')} · MC: {outline.mc_name}")
    st.progress(done / total, text=f"{done} of {total} chapters written")

    c1, c2, c3, c4 = st.columns(4)
    if done < total:
        verb = "Resume" if done else "Generate novel"
        if c1.button(verb, type="primary", disabled=svc.jobs.busy, width="stretch"):
            def run(job):
                generate_novel(pid, svc.projects, svc.retriever, job.update, job.stop.is_set)
            start("novel", f"Writing '{outline.title}'", run)
    else:
        c1.success("Complete")
    if done:
        chapters = svc.projects.chapters(pid)
        c2.download_button("Download .md", to_markdown(outline, chapters), f"{pid}.md", "text/markdown", width="stretch")
        c3.download_button("Download .epub", to_epub(outline, chapters), f"{pid}.epub", "application/epub+zip", width="stretch")
        with c4.popover("Rewind", width="stretch"):
            keep = st.number_input("Keep chapters up to", 0, done, done, key=f"keep-{pid}")
            st.caption("Later chapters are deleted so you can regenerate them.")
            if st.button("Delete later chapters", disabled=svc.jobs.busy or keep == done):
                svc.projects.rewind(pid, int(keep))
                st.rerun()

    plan, read = st.tabs(["Master outline", "Read"])
    with plan:
        outline_editor(pid, outline, done)
    with read:
        if not done:
            st.info("Chapters appear here as they are finished.")
        else:
            i = st.selectbox("Chapter", range(1, done + 1), index=done - 1,
                             format_func=lambda i: f"{i}. {outline.chapter_beat_sheet[i - 1].title}")
            saved = svc.projects.load_state(pid)
            score = saved.chapter_scores.get(i)
            if score is not None and score >= 0:
                st.caption(f"Editor score: {score}/10")
            elif i in saved.chapter_scores:
                st.warning("Not reviewed: the AI editor's reply could not be read. Check this chapter yourself.")
            if notes := saved.chapter_notes.get(i):
                with st.expander(f"Unresolved editor notes ({len(notes)})"):
                    st.markdown("\n".join(f"- {n}" for n in notes))
            st.markdown(chapters[i - 1])


# --- Page -----------------------------------------------------------------------------------
st.title("Multiverse Creator")
model_sidebar()
job_panel()
t1, t2, t3 = st.tabs(["1. Library & Ingestion", "2. Book Lore Q&A Agent", "3. Multiverse Novel Studio"])
with t1:
    library_tab()
with t2:
    qa_tab()
with t3:
    studio_tab()
