"""
evaluate.py  —  Run agent on eval_dataset.json.
Measures: latency, field accuracy, exact match, LLM accuracy score.

Usage:  python evaluate.py
"""
import json, time, logging, os
from openai import OpenAI
from dotenv import load_dotenv
from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import planner_node, extractor_node, validator_node, error_handler_node
from graph import route_after_validation, route_after_error
from metrics import field_accuracy, exact_match

load_dotenv()
logging.basicConfig(level=logging.WARNING)

_llm = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY"),
)

# ── LLM-as-judge: same model scores the extraction 0-10 ──────────────────────
def llm_accuracy_score(input_text: str, ground_truth: dict, predicted: dict):
    prompt = f"""You are evaluating a data extraction result.

INPUT:
{input_text}

GROUND TRUTH:
{json.dumps(ground_truth, indent=2)}

PREDICTED:
{json.dumps(predicted, indent=2)}

Compare them field by field. Reply with ONLY this JSON, nothing else:
{{"score": <integer 0-10>, "reason": "<one sentence>"}}

10 = perfect match, 0 = completely wrong."""
    try:
        resp = _llm.chat.completions.create(
            model="meta/llama-3.3-70b-instruct",
            messages=[
                {"role": "system", "content": "You are an evaluator. Return only valid JSON."},
                {"role": "user",   "content": prompt},
            ],
            temperature=0.1,
            max_tokens=120,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            raw = "\n".join(raw.split("\n")[1:]).rstrip("`").strip()
        data   = json.loads(raw)
        score  = max(0, min(10, int(data.get("score", 0))))
        reason = data.get("reason", "")
        return round(score / 10, 2), reason
    except Exception as e:
        return 0.0, f"judge error: {e}"

# ── Eval graph — no DB writes ─────────────────────────────────────────────────
def _build_eval_graph():
    def noop_storage(state, **_):
        return {**state, "status": "done"}
    g = StateGraph(AgentState)
    g.add_node("planner",       planner_node)
    g.add_node("extractor",     extractor_node)
    g.add_node("validator",     validator_node)
    g.add_node("storage",       noop_storage)
    g.add_node("error_handler", error_handler_node)
    g.set_entry_point("planner")
    g.add_edge("planner",   "extractor")
    g.add_edge("extractor", "validator")
    g.add_edge("storage",   END)
    g.add_conditional_edges("validator",     route_after_validation,
                            {"storage": "storage", "error_handler": "error_handler"})
    g.add_conditional_edges("error_handler", route_after_error,
                            {"extractor": "extractor", END: END})
    return g.compile()

# ── Main ──────────────────────────────────────────────────────────────────────
def run_evaluation():
    with open("eval_dataset.json") as f:
        dataset = json.load(f)

    app     = _build_eval_graph()
    results = []

    print("\nRunning evaluation...\n")
    for sample in dataset:
        print(f"  [{sample['id']}] ", end="", flush=True)

        start = time.time()
        final = app.invoke({
            "raw_input": sample["input"],
            "plan": None, "extracted_data": None,
            "validated_result": None, "errors": [],
            "retry_count": 0, "status": "planning",
        })
        latency = round(time.time() - start, 3)

        predicted = None
        if final.get("validated_result"):
            predicted = final["validated_result"].model_dump()
        elif final.get("extracted_data"):
            predicted = final["extracted_data"]

        gt = sample["ground_truth"]

        fa         = field_accuracy(gt, predicted) if predicted else {"score": 0.0}
        em         = exact_match(gt, predicted)    if predicted else 0
        llm_sc, llm_reason = llm_accuracy_score(sample["input"], gt, predicted) if predicted else (0.0, "no prediction")

        print(f"field={fa['score']:.0%}  llm={llm_sc:.0%}  exact={em}  {latency}s")

        results.append({
            "id":              sample["id"],
            "latency_s":       latency,
            "field_accuracy":  fa["score"],
            "exact_match":     em,
            "llm_score":       llm_sc,
            "llm_reason":      llm_reason,
            "validation_pass": final["status"] == "done",
            "retries":         final["retry_count"],
        })

    n = len(results)
    summary = {
        "samples":              n,
        "avg_latency_s":        round(sum(r["latency_s"]       for r in results) / n, 3),
        "avg_field_accuracy":   round(sum(r["field_accuracy"]  for r in results) / n, 4),
        "exact_match_rate":     round(sum(r["exact_match"]     for r in results) / n, 4),
        "avg_llm_score":        round(sum(r["llm_score"]       for r in results) / n, 4),
        "validation_pass_rate": round(sum(r["validation_pass"] for r in results) / n, 4),
        "per_sample":           results,
    }

    w = 50
    print("\n" + "=" * w)
    print("  EVALUATION REPORT")
    print("=" * w)
    print(f"  Samples             : {summary['samples']}")
    print(f"  Avg Latency         : {summary['avg_latency_s']} s")
    print(f"  Avg Field Accuracy  : {summary['avg_field_accuracy']:.2%}")
    print(f"  Exact Match Rate    : {summary['exact_match_rate']:.2%}")
    print(f"  Avg LLM Score       : {summary['avg_llm_score']:.2%}")
    print(f"  Validation Pass     : {summary['validation_pass_rate']:.2%}")
    print("=" * w)
    print("  Per sample breakdown:")
    print("-" * w)
    for r in results:
        tick = "PASS" if r["validation_pass"] else "FAIL"
        print(f"  {r['id']}  [{tick}]")
        print(f"    Latency       : {r['latency_s']} s")
        print(f"    Field Acc     : {r['field_accuracy']:.2%}")
        print(f"    LLM Score     : {r['llm_score']:.2%}  — {r['llm_reason']}")
        print(f"    Exact Match   : {'Yes' if r['exact_match'] else 'No'}   Retries: {r['retries']}")
        print()
    print("=" * w)

    with open("eval_report.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print("  Saved → eval_report.json\n")
    return summary

if __name__ == "__main__":
    run_evaluation()
