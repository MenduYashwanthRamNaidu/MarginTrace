from pathlib import Path
from typing import TypedDict

import pymupdf

class Passage(TypedDict):
    passage_id: str
    paper_id: str
    pdf_page: str
    text: str

def load_passages(pdf_path: str| Path) -> list[Passage]:
    pdf_path = Path(pdf_path)
    paper_id = pdf_path.stem
    passages: list[Passage] = []
    flags = pymupdf.TEXTFLAGS_BLOCKS | pymupdf.TEXT_DEHYPHENATE

    with pymupdf.open(pdf_path) as document:
        for pdf_page, page in enumerate(document, start=1):
            for block in page.get_text("blocks", flags=flags):
                _, _, _, _, raw_text, block_number, block_type = block

                if block_type != 0:
                    continue

                text = " ".join(raw_text.split())
                if text:
                    passages.append({
                        "passage_id": f"{paper_id}_p{pdf_page}_b{block_number}",
                        "paper_id": paper_id,
                        "pdf_page": pdf_page,
                        "text": text
                    })

    return passages