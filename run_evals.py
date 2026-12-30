import json
from pathlib import Path
 
from omega_entry import agent
 
 
CASES_PATH = Path(__file__).resolve().parent / "evals" / "cases.json"
 
 
def main() -> int:
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    passed = 0
 
    for case in cases:
        print(f"\nRunning {case['id']}...", flush=True)
 
        graph_input = {"claim": case["claim"]}
        if case["paper_id"]:
            graph_input["paper_id"] = case["paper_id"]
 
        try:
            result = agent.invoke(graph_input)["result"]
            actual_verdict = result["verdict"]
            citations = result["citations"]
            cited_papers = {citation["paper_id"] for citation in citations}
 
            expected_paper = case["expected_citation_paper"]
            expected_papers = {expected_paper} if expected_paper else set()
 
            verdict_ok = actual_verdict == case["expected_verdict"]
            if case['paper_id'] is None and expected_papers:
                citations_ok = expected_papers.issubset(cited_papers)
            else:
                citations_ok = cited_papers == expected_papers
                
            case_passed = verdict_ok and citations_ok
 
            if case_passed:
                passed += 1
 
            status = "PASS" if case_passed else "FAIL"
            print(f"{status} | {case['claim']}")
            print(f"  Expected verdict: {case['expected_verdict']}")
            print(f"  Actual verdict:   {actual_verdict}")
            print(f"  Expected papers:  {sorted(expected_papers)}")
            print(f"  Cited papers:     {sorted(cited_papers)}")
            print(f"  Explanation:      {result['explanation']}")
 
            for citation in citations:
                print(
                    f"  {citation['paper_id']} page {citation['pdf_page']}: "
                    f"{citation['quote']}"
                )
        except Exception as error:
            print(f"ERROR | {type(error).__name__}: {error}")
 
    print(f"\n{passed}/{len(cases)} cases passed")
    return 0 if passed == len(cases) else 1
 
 
if __name__ == "__main__":
    raise SystemExit(main())