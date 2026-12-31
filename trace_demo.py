import json
import os
from pathlib import Path
 
from dotenv import load_dotenv
from fi_instrumentation import register
from fi_instrumentation.fi_types import ProjectType
from traceai_langchain import LangChainInstrumentor
 
 
def main():
    load_dotenv(Path(__file__).with_name(".env"))
 
    if not os.getenv("FI_API_KEY") or not os.getenv("FI_SECRET_KEY"):
        raise SystemExit("Set FI_API_KEY and FI_SECRET_KEY in .env.")
 
    provider = register(
        project_name="margintrace",
        project_type=ProjectType.OBSERVE,
        verbose=False,
    )
 
    try:
        LangChainInstrumentor().instrument(tracer_provider=provider)

        from omega_entry import agent
 
        claim = (
            "SQuAD v1.0 contains 107,785 question-answer pairs, "
            "and the paper reports human performance of 86.8% F1."
        )
        tracer = provider.get_tracer("margintrace")
 
        with tracer.start_as_current_span("margintrace.check_claim") as span:
            span.set_attribute("fi.span.kind", "chain")
            span.set_attribute("input.value", claim)
 
            result = agent.invoke(
                {"claim": claim, "paper_id": "squad"}
            )["result"]
 
            quotes = "\n\n".join(
                citation["quote"] for citation in result["citations"]
            )
            span.set_attribute("output.value", result["explanation"])
            span.set_attribute("margintrace.evidence", quotes)
            span.set_attribute("margintrace.verdict", result["verdict"])
 
        print(json.dumps(result, indent=2, ensure_ascii=False))
    finally:
        provider.shutdown()
 
 
if __name__ == "__main__":
    main()