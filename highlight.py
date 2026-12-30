from pathlib import Path
 
import pymupdf
 
 
def highlighted_pdf(
    pdf_path: str | Path,
    pdf_page: int,
    quote: str,
) -> tuple[bytes, bool]:
    """Return the full PDF preview and whether the quote was highlighted."""
    with pymupdf.open(pdf_path) as document:
        if not 1 <= pdf_page <= len(document):
            raise ValueError(f"PDF page {pdf_page} is out of range.")
 
        page = document[pdf_page - 1]
        quote = " ".join(quote.split())
        matches = page.search_for(quote, quads=True) if quote else []
 
        if matches:
            page.add_highlight_annot(matches)
            document.bake(annots=True, widgets=False)
 
        return document.tobytes(), bool(matches)