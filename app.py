from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator
 
import pymupdf
import streamlit as st
from streamlit_pdf_viewer import pdf_viewer
 
from futureagi_tracing import get_trace_provider, invoke_claim
from graph import build_graph
from highlight import highlighted_pdf
from ingest import load_passages
from semantic_retrieve import SemanticRetriever
 
 
DATA_DIR = Path(__file__).resolve().parent / "data"
ALL_PAPERS = "library/all"
LIBRARY_MODE = "Paper library"
UPLOAD_MODE = "Upload a PDF"
UPLOAD_PAPER_ID = "uploaded_pdf"
MAX_UPLOAD_MB = 25
 
 
def paper_title(paper_id: str) -> str:
    if paper_id == ALL_PAPERS:
        return "All papers"
 
    title = " ".join(paper_id.replace("_", " ").replace("-", " ").split())
    return title or paper_id
 
 
@st.cache_resource(show_spinner=False, max_entries=1)
def get_library_agent(library_files: tuple[tuple[Path, int], ...]):
    get_trace_provider()
 
    passages = [
        passage
        for pdf_path, _ in library_files
        for passage in load_passages(pdf_path)
    ]
    return build_graph(SemanticRetriever(passages))
 
 
@contextmanager
def temporary_pdf(pdf_bytes: bytes) -> Iterator[Path]:
    """Give the ingestion and highlight functions a temporary PDF path."""
    with TemporaryDirectory(prefix="margintrace-") as directory:
        pdf_path = Path(directory) / f"{UPLOAD_PAPER_ID}.pdf"
        pdf_path.write_bytes(pdf_bytes)
        yield pdf_path
 
 
def open_pdf(paper_id: str, page: int = 1, quote: str | None = None) -> None:
    revision = st.session_state.get("pdf_revision", 0) + 1
    st.session_state["pdf_revision"] = revision
    st.session_state["pdf_view"] = {
        "paper_id": paper_id,
        "page": page,
        "quote": quote,
    }
 
 
def close_pdf() -> None:
    st.session_state.pop("pdf_view", None)
 
 
def reset_document() -> None:
    st.session_state.pop("uploaded_document", None)
    st.session_state.pop("report", None)
    close_pdf()
 
 
def on_paper_change() -> None:
    st.session_state.pop("report", None)
 
    if st.session_state.get("pdf_view") is None:
        return
 
    scope = st.session_state["paper_scope"]
    if scope == ALL_PAPERS:
        close_pdf()
    else:
        open_pdf(scope)
 
 
def load_uploaded_document(uploaded_file):
    existing = st.session_state.get("uploaded_document")
    if existing is not None:
        return existing
 
    if uploaded_file.size > MAX_UPLOAD_MB * 1024 * 1024:
        st.error(f"Upload a PDF that is {MAX_UPLOAD_MB} MB or smaller.")
        return None
 
    pdf_bytes = uploaded_file.getvalue()
    try:
        with temporary_pdf(pdf_bytes) as pdf_path:
            passages = load_passages(pdf_path)
    except (pymupdf.FileDataError, ValueError, RuntimeError):
        st.error("Couldn’t read the PDF. Try a valid PDF without password protection.")
        return None
 
    if not passages:
        st.warning("No selectable text found. Try a text-based PDF.")
        return None
 
    document = {
        "name": uploaded_file.name,
        "bytes": pdf_bytes,
        "agent": build_graph(SemanticRetriever(passages)),
    }
    st.session_state["uploaded_document"] = document
    return document
 
 
def check_claim(agent, claim: str, scope: str) -> dict:
    inputs = {"claim": claim}
    if scope != ALL_PAPERS:
        inputs["paper_id"] = scope
 
    output = invoke_claim(agent, inputs)
    if "result" not in output:
        raise RuntimeError("The graph stopped before producing a verdict.")
 
    return output["result"]
 
 
st.set_page_config(page_title="MarginTrace", layout="wide")
 
st.html("""
<style>
.st-key-close_pdf_button button {
    width: 2.25rem;
    min-width: 2.25rem;
    height: 2.25rem;
    min-height: 2.25rem;
    padding: 0;
    border-radius: 50%;
}
.st-key-close_pdf_button button p {
    font-size: 1.35rem;
    1;
}
</style>
""")
 
papers = {
    path.stem: path
    for path in sorted(DATA_DIR.glob("*"), key=lambda path: path.name.casefold())
    if path.is_file() and path.suffix.lower() == ".pdf"
}
library_files = tuple(
    (path, path.stat().st_mtime_ns) for path in papers.values()
)
 
if st.session_state.get("library_files") != library_files:
    if st.session_state.get("document_source", LIBRARY_MODE) == LIBRARY_MODE:
        st.session_state.pop("paper_scope", None)
        st.session_state.pop("report", None)
        close_pdf()
    st.session_state["library_files"] = library_files
 
if st.session_state.get("pdf_view") is None:
    _, controls, _ = st.columns([1, 2, 1])
    pdf_column = None
else:
    controls, pdf_column = st.columns([1, 2], gap="medium")
 
agent = None
uploaded_document = None
 
with controls:
    st.title("MarginTrace")
    mode = st.radio(
        "Document source",
        [LIBRARY_MODE, UPLOAD_MODE],
        horizontal=True,
        key="document_source",
        on_change=reset_document,
    )
 
    if mode == LIBRARY_MODE:
        if papers:
            scope = st.selectbox(
                "Search in",
                [ALL_PAPERS, *papers],
                format_func=paper_title,
                key="paper_scope",
                on_change=on_paper_change,
                help="Type part of a filename to find a paper.",
            )
            with st.spinner("Loading the search model and indexing the papers…"):
                try:
                    agent = get_library_agent(library_files)
                except (pymupdf.FileDataError, ValueError, RuntimeError) as error:
                    st.error(f"Couldn’t load the paper library: {error}")
        else:
            st.info("The library is empty. Upload a PDF to check a claim.")
    else:
        scope = UPLOAD_PAPER_ID
        uploaded_file = st.file_uploader(
            f"Choose a PDF up to {MAX_UPLOAD_MB} MB",
            type=["pdf"],
            key="pdf_upload",
            on_change=reset_document,
        )
 
        if uploaded_file is not None:
            with st.spinner("Indexing your PDF…"):
                uploaded_document = load_uploaded_document(uploaded_file)
 
            if uploaded_document is not None:
                agent = uploaded_document["agent"]
                st.caption(
                    "Relevant excerpts are sent to Gemini for claim checking "
                    "and may appear in Future AGI when tracing is enabled."
                )
 
    if agent is not None:
        if scope != ALL_PAPERS and st.session_state.get("pdf_view") is None:
            st.button("Open PDF", on_click=open_pdf, args=(scope,))
 
        with st.form("claim_form"):
            claim = st.text_area("Claim", key="claim_input")
            submitted = st.form_submit_button("Check claim", type="primary")
 
        if submitted:
            claim = claim.strip()
            if not claim:
                st.warning("Enter a claim to check.")
            else:
                st.session_state.pop("report", None)
 
                current_view = st.session_state.get("pdf_view")
                if current_view and current_view["quote"]:
                    open_pdf(current_view["paper_id"])
 
                try:
                    with st.spinner("Checking the claim…"):
                        result = check_claim(agent, claim, scope)
                except Exception as error:
                    st.error(f"The claim check failed ({type(error).__name__}).")
                else:
                    st.session_state["report"] = {
                        "claim": claim,
                        "scope": scope,
                        "result": result,
                    }
 
        report = st.session_state.get("report")
        if report:
            result = report["result"]
            source_name = (
                uploaded_document["name"]
                if uploaded_document
                else paper_title(report["scope"])
            )
            st.caption(f"Checked in {source_name}")
            st.text(report["claim"])
 
            if result["verdict"] == "supported":
                st.success("Supported")
            elif result["verdict"] == "contradicted":
                st.warning("Contradicted")
            else:
                st.info("Insufficient evidence")
 
            st.write(result["explanation"])
 
            for index, citation in enumerate(result["citations"], start=1):
                paper_id = citation["paper_id"]
                page = citation["pdf_page"]
                quote = citation["quote"]
                title = (
                    uploaded_document["name"]
                    if uploaded_document
                    else paper_title(paper_id)
                )
 
                st.button(
                    f"{title} · Page {page} · Evidence {index}",
                    key=f"evidence-{index}",
                    on_click=open_pdf,
                    args=(paper_id, page, quote),
                )
                st.caption(quote)
 
if pdf_column is not None:
    with pdf_column:
        view = st.session_state["pdf_view"]
        paper_id = view["paper_id"]
        page = view["page"]
        quote = view["quote"]
        title = (
            uploaded_document["name"]
            if uploaded_document
            else paper_title(paper_id)
        )
 
        heading, close_button = st.columns([4, 1])
        heading.subheader(title)
        close_button.button(
            "×",
            key="close_pdf_button",
            help="Close PDF",
            on_click=close_pdf,
        )
 
        found = True
        if uploaded_document:
            pdf_bytes = uploaded_document["bytes"]
            if quote:
                with temporary_pdf(pdf_bytes) as pdf_path:
                    pdf_bytes, found = highlighted_pdf(pdf_path, page, quote)
        else:
            pdf_path = papers[paper_id]
            if quote:
                pdf_bytes, found = highlighted_pdf(pdf_path, page, quote)
            else:
                pdf_bytes = pdf_path.read_bytes()
 
        if not found:
            st.caption("Opened the cited page. The quote couldn’t be highlighted.")
 
        pdf_viewer(
            pdf_bytes,
            width="100%",
            height=750,
            scroll_to_page=page,
            render_text=True,
            key=f"pdf-{st.session_state['pdf_revision']}",
        )