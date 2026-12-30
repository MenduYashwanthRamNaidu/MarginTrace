import argparse
import json
from pathlib import Path
from uuid import uuid4
 
 
def main():
    parser = argparse.ArgumentParser(
        description="Pause and resume a MarginTrace fact-check."
    )
    parser.add_argument("action", choices=["start", "resume"])
    parser.add_argument("thread_id", nargs="?")
    parser.add_argument("--claim", help="Claim to check when starting a run")
    parser.add_argument("--paper-id", help="Limit the search to one paper")
    args = parser.parse_args()
 
    if args.action == "start":
        if not args.claim or not args.claim.strip():
            parser.error("start requires a non-empty --claim")
        if args.thread_id:
            parser.error("start generates a new thread ID")
    else:
        if not args.thread_id:
            parser.error("resume requires the thread ID printed by start")
        if args.claim is not None or args.paper_id is not None:
            parser.error("resume uses the claim and paper saved by start")
 
    from langgraph.checkpoint.sqlite import SqliteSaver
 
    from graph import build_graph
    from omega_entry import retriever
 
    thread_id = args.thread_id or uuid4().hex
    config = {"configurable": {"thread_id": thread_id}}
 
    db_path = Path(__file__).resolve().parent / ".omega" / "resume-demo.sqlite"
    db_path.parent.mkdir(exist_ok=True)
 
    with SqliteSaver.from_conn_string(str(db_path)) as saver:
        graph = build_graph(retriever, checkpointer=saver)
 
        if args.action == "start":
            graph_input = {"claim": args.claim.strip()}
            if args.paper_id:
                graph_input["paper_id"] = args.paper_id
 
            graph.invoke(
                graph_input,
                config,
                interrupt_before=["draft_verdict"],
            )
 
            pending = graph.get_state(config).next
            if pending != ("draft_verdict",):
                raise RuntimeError(f"Unexpected pending nodes: {pending}")
 
            print(f"Paused before draft_verdict. Thread ID: {thread_id}")
            return
 
        if graph.get_state(config).next != ("draft_verdict",):
            raise SystemExit("No paused verdict step for that thread ID.")
 
        result = graph.invoke(None, config)["result"]
        print(json.dumps(result, indent=2, ensure_ascii=False))
 
 
if __name__ == "__main__":
    main()