from pathlib import Path
 
import streamlit as st
from streamlit_pdf_viewer import pdf_viewer
 
from highlight import highlighted_pdf
from futureagi_tracing import get_trace_provider, invoke_claim 
 
DATA_DIR = Path(__file__).resolve().parent / "data"
ALL_PAPERS = "All papers"
 
PAPER_TITLES = {
    "qasper": "QASPER",
    "squad": "SQuAD",
    "natural_questions": "Natural Questions",
}
 
 
def paper_title(paper_id: str) -> str:
    return PAPER_TITLES.get(paper_id, paper_id)
 
 
@st.cache_resource(show_spinner=False)
def get_agent():
    get_trace_provider()

    from omega_entry import agent
 
    return agent
 
 
def open_pdf(paper_id: str, page: int = 1, quote: str | None = None) -> None:
    revision = st.session_state.get("pdf_revision", 0) + 1
    st.session_state["pdf_revision"] = revision
    st.session_state["pdf_view"] = {
        "paper_id": paper_id,
        "page": page,
        "quote": quote,
    }
 
 
def close_pdf() -> None:
    st.session_state["pdf_view"] = None
 
 
def on_paper_change() -> None:
    if st.session_state.get("pdf_view") is None:
        return
 
    paper_id = st.session_state["paper_scope"]
    if paper_id == ALL_PAPERS:
        close_pdf()
    else:
        open_pdf(paper_id)
 
 
def check_claim(claim: str, scope: str) -> dict:
    inputs = {"claim": claim}
    if scope != ALL_PAPERS:
        inputs["paper_id"] = scope
 
    output = invoke_claim(get_agent(), inputs)
    if "result" not in output:
        raise RuntimeError("The graph stopped before producing a verdict.")
 
    return output["result"]
 
 
st.set_page_config(page_title="MarginTrace", layout="wide")
 
papers = {path.stem: path for path in sorted(DATA_DIR.glob("*.pdf"))}
if not papers:
    st.warning("Add a PDF to the data folder to get started.")
    st.stop()
 
if st.session_state.get("pdf_view") is None:
    _, controls, _ = st.columns([1, 2, 1])
    pdf_column = None
else:
    controls, pdf_column = st.columns([1, 2], gap="medium")
 
with controls:
    st.title("MarginTrace")
 
    with st.spinner("Loading the search model and indexing the papers…"):
        get_agent()
 
    scope = st.selectbox(
        "Search in",
        [ALL_PAPERS, *papers],
        format_func=paper_title,
        key="paper_scope",
        on_change=on_paper_change,
    )
 
    if scope != ALL_PAPERS and st.session_state.get("pdf_view") is None:
        st.button("Open PDF", on_click=open_pdf, args=(scope,))
 
    with st.form("claim_form"):
        claim = st.text_area(
            "Claim",
            placeholder="QASPER contains 5,049 questions.",
            key="claim_input",
        )
        submitted = st.form_submit_button("Check claim", type="primary")
 
    if submitted:
        claim = claim.strip()
        if not claim:
            st.warning("Enter a claim to check.")
        else:
            st.session_state.pop("report", None)
 
            # Clear the previous claim's highlight if a PDF is already open.
            current_view = st.session_state.get("pdf_view")
            if current_view and current_view["quote"]:
                open_pdf(current_view["paper_id"])
 
            try:
                with st.spinner("Checking the claim…"):
                    result = check_claim(claim, scope)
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
 
        st.caption(f"Checked in {paper_title(report['scope'])}")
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
 
            st.button(
                f"{paper_title(paper_id)} · Page {page} · Evidence {index}",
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
 
        heading, close_button = st.columns([4, 1])
        heading.subheader(paper_title(paper_id))
        close_button.button("Close PDF", on_click=close_pdf)
 
        pdf_path = papers[paper_id]
        if quote:
            pdf_bytes, found = highlighted_pdf(pdf_path, page, quote)
            if not found:
                st.caption(
                    "Opened the cited page. The quote couldn’t be highlighted."
                )
        else:
            pdf_bytes = pdf_path.read_bytes()
 
        pdf_viewer(
            pdf_bytes,
            width="100%",
            height=750,
            scroll_to_page=page,
            render_text=True,
            key=f"pdf-{st.session_state['pdf_revision']}",
        )
