import argparse
from functools import lru_cache
from pathlib import Path
 
from sentence_transformers import SentenceTransformer
 
from ingest import Passage, load_passages
 
 
@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
 
 
class SemanticRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        if not passages:
            raise ValueError("No text passages found in the selected PDFs.")
 
        self.passages = passages
        self.model = get_embedding_model()
        self.embeddings = self.model.encode(
            [passage["text"] for passage in passages],
            normalize_embeddings=True,
        )
 
    def search(
        self,
        claim: str,
        paper_id: str | None = None,
        top_k: int = 5,
    ) -> list[Passage]:
        query_embedding = self.model.encode(claim, normalize_embeddings=True)
        scores = self.embeddings @ query_embedding
 
        candidates = [
            index
            for index, passage in enumerate(self.passages)
            if paper_id is None or passage["paper_id"] == paper_id
        ]
        ranked = sorted(candidates, key=lambda index: scores[index], reverse=True)
 
        return [self.passages[index] for index in ranked[:top_k]]
 
 
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("claim")
    parser.add_argument("--paper", help="PDF filename without extension")
    args = parser.parse_args()
 
    passages = [
        passage
        for pdf_path in sorted(Path("data").glob("*.pdf"))
        for passage in load_passages(pdf_path)
    ]
 
    paper_ids = {passage["paper_id"] for passage in passages}
    if not paper_ids:
        raise ValueError("No readable PDF text found in data/.")
 
    if args.paper is not None and args.paper not in paper_ids:
        parser.error(f"Unknown paper. Available papers: {', '.join(sorted(paper_ids))}")
 
    retriever = SemanticRetriever(passages)
    for passage in retriever.search(args.claim, paper_id=args.paper):
        print(f"\n{passage['passage_id']} | PDF page {passage['pdf_page']}")
        print(passage["text"][:450])
        print()
 
 
if __name__ == "__main__":
    main()
