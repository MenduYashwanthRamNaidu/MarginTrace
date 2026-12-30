import argparse
import json
from pathlib import Path
from uuid import uuid4
 
from langgraph.checkpoint.sqlite import SqliteSaver
 
from graph import build_graph
from omega_entry import passages, retriever
from semantic_retrieve import SemanticRetriever
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["start", "resume"])
    parser.add_argument("thread_id", nargs="?")
    args = parser.parse_args()
 
    if args.action == "resume" and not args.thread_id:
        parser.error("resume requires the thread ID printed by start")
 
    thread_id = args.thread_id or uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
 
    db_path = Path(__file__).resolve().parent / ".omega" / "resume-demo.sqlite"
    db_path.parent.mkdir(exist_ok=True)
 
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        graph = build_graph(retriever, checkpointer=saver)
 
        if args.action == "start":
            graph.invoke(
                {
                    "claim": "SQuAD v1.0 contains 107,785 question-answer pairs.",
                    "paper_id": "squad",
                },
                config,
                interrupt_before=["draft_verdict"],
            )
            pending = graph.get_state(config).next
            if pending != ("draft_verdict",):
                raise RuntimeError(f"Unexpected pending nodes: {pending}")
            print(f"Paused before draft_verdict. Thread ID: {thread_id}")
        else:
            if graph.get_state(config).next != ("draft_verdict",):
                raise SystemExit("No paused verdict step for that thread ID.")
            result = graph.invoke(None, config)["result"]
            print(json.dumps(result, indent=2))
 
 
if __name__ == "__main__":
    main()
