from typing import NotRequired, TypedDict
from langgraph.graph import START, END, StateGraph
from ingest import Passage
from semantic_retrieve import SemanticRetriever
from verdict import draft_verdict, verify_verdict

class FactCheckState(TypedDict):
    claim: str
    paper_id: NotRequired[str]
    evidence: NotRequired[list[Passage]]
    draft: NotRequired[dict]
    result: NotRequired[dict]

def build_graph(retriever: SemanticRetriever, *, checkpointer=None):
    passages = retriever.passages
    positions = {
        passage["passage_id"]: index
        for index, passage in enumerate(passages)
    }

    def draft_node(state: FactCheckState) -> dict:
        return {
            "draft": draft_verdict(state["claim"], state["evidence"]),  
        }

    def verify_node(state: FactCheckState) -> dict:
        return {
            "result": verify_verdict(
                state["claim"], state["evidence"], state["draft"]
            ),
        }

    def retrieve_evidence(state: FactCheckState) -> dict[str, list[Passage]]:
        matches = retriever.search(
            state["claim"],
            paper_id=state.get("paper_id"),
        )

        evidence = {passage["passage_id"]: passage for passage in matches}

        for match in matches:
            index = positions[match["passage_id"]]
            start = max(0, index - 1)

            for nearby in passages[start:index+2]:
                if nearby["paper_id"] == match["paper_id"]:
                    evidence.setdefault(nearby["passage_id"], nearby)

        return {"evidence": list(evidence.values())}

    builder = StateGraph(FactCheckState)

    #Nodes
    builder.add_node("retrieve_evidence", retrieve_evidence)
    builder.add_node("draft_verdict", draft_node)
    builder.add_node("verify_verdict", verify_node)

    #Edges
    builder.add_edge(START, "retrieve_evidence")
    builder.add_edge("retrieve_evidence", "draft_verdict")
    builder.add_edge("draft_verdict", "verify_verdict")
    builder.add_edge("verify_verdict", END)

    return builder.compile(checkpointer=checkpointer)