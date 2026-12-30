from pathlib import Path
from dotenv import load_dotenv 
from graph import build_graph
from ingest import load_passages
from semantic_retrieve import SemanticRetriever
 
load_dotenv(Path(__file__).with_name(".env"))
data_dir = Path(__file__).resolve().parent / "data"

passages = [
    passage
    for pdf_path in sorted(data_dir.glob("*.pdf"))
    for passage in load_passages(pdf_path)
]

retriever = SemanticRetriever(passages)
agent = build_graph(retriever)