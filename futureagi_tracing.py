import os
from functools import lru_cache
from pathlib import Path
 
from dotenv import load_dotenv
 
 
@lru_cache(maxsize=1)
def get_trace_provider():
    load_dotenv(Path(__file__).with_name(".env"))
 
    if os.getenv("MARGINTRACE_TRACING", "false").strip().lower() != "true":
        return None
 
    if not os.getenv("FI_API_KEY") or not os.getenv("FI_SECRET_KEY"):
        raise RuntimeError(
            "Set FI_API_KEY and FI_SECRET_KEY in .env to enable tracing."
        )
 
    from fi_instrumentation import register
    from fi_instrumentation.fi_types import ProjectType
    from traceai_langchain import LangChainInstrumentor
 
    provider = register(
        project_name="margintrace",
        project_type=ProjectType.OBSERVE,
        verbose=False,
    )
    LangChainInstrumentor().instrument(tracer_provider=provider)
    return provider
 
 
def invoke_claim(agent, graph_input):
    provider = get_trace_provider()
    if provider is None:
        return agent.invoke(graph_input)
 
    tracer = provider.get_tracer("margintrace")
    with tracer.start_as_current_span("margintrace.check_claim") as span:
        span.set_attribute("fi.span.kind", "chain")
        span.set_attribute("input.value", graph_input["claim"])
 
        state = agent.invoke(graph_input)
        result = state["result"]
        quotes = "\n\n".join(
            citation["quote"] for citation in result["citations"]
        )
 
        span.set_attribute("output.value", result["explanation"])
        span.set_attribute("margintrace.evidence", quotes)
        span.set_attribute("margintrace.verdict", result["verdict"])
 
    return state