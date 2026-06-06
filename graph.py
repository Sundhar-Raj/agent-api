from functools import partial
from langgraph.graph import StateGraph, END
from state import AgentState
from nodes import (planner_node, extractor_node, validator_node,
                   storage_node, error_handler_node)

def route_after_validation(state: AgentState) -> str:
    return "storage" if state["status"] == "storing" else "error_handler"

def route_after_error(state: AgentState) -> str:
    return "extractor" if state["status"] == "extracting" else END

def build_graph(collection):
    g = StateGraph(AgentState)
    g.add_node("planner",       planner_node)
    g.add_node("extractor",     extractor_node)
    g.add_node("validator",     validator_node)
    g.add_node("storage",       partial(storage_node, collection=collection))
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
