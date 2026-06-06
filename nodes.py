import json, logging
from pydantic import ValidationError
from state import AgentState
from llm import Data_Extraction
from validate import ExtractionResult

logger = logging.getLogger(__name__)
MAX_RETRIES = 3

def _normalize_extraction_payload(payload: dict, raw_input: str) -> dict:
    """
    Make extractor output resilient to minor LLM schema drift.
    Ensures content.raw_text is always a string as required by Pydantic schema.
    """
    if not isinstance(payload, dict):
        return payload

    content = payload.get("content")
    if content is None:
        content = {}
        payload["content"] = content
    elif not isinstance(content, dict):
        content = {"raw_text": str(content)}
        payload["content"] = content

    raw_text = content.get("raw_text")
    if raw_text is None:
        content["raw_text"] = raw_input
    elif not isinstance(raw_text, str):
        content["raw_text"] = str(raw_text)
    elif not raw_text.strip():
        content["raw_text"] = raw_input

    return payload

def planner_node(state: AgentState) -> AgentState:
    raw  = state["raw_input"]
    plan = {
        "input_length":        len(raw),
        "is_email":            any(kw in raw.lower() for kw in ["from:", "to:", "subject:", "@"]),
        "language_hint":       "en",
        "extraction_strategy": "full",
        "notes":               [],
    }
    if len(raw) < 30:
        plan["extraction_strategy"] = "minimal"
        plan["notes"].append("Short input — many fields may be null")
    if plan["is_email"]:
        plan["notes"].append("Detected email format — prioritise basic_info fields")
    logger.info("Planner: %s", plan)
    return {**state, "plan": plan, "status": "extracting"}

def extractor_node(state: AgentState) -> AgentState:
    raw  = state["raw_input"]
    plan = state.get("plan", {})
    plan_context = (" Notes: " + "; ".join(plan["notes"]) + ".") if plan.get("notes") else ""
    enriched = f"{raw}{plan_context}"
    try:
        result = Data_Extraction(enriched)
        if isinstance(result, str):
            cleaned = result.strip()
            if cleaned.startswith("```"):
                cleaned = "\n".join(cleaned.split("\n")[1:])
            if cleaned.endswith("```"):
                cleaned = "\n".join(cleaned.split("\n")[:-1])
            result = json.loads(cleaned)
        result = _normalize_extraction_payload(result, raw)
        logger.info("Extractor OK")
        return {**state, "extracted_data": result, "status": "validating"}
    except Exception as e:
        logger.warning("Extractor failed: %s", e)
        return {**state, "extracted_data": None,
                "errors": state["errors"] + [f"Extraction error: {e}"], "status": "validating"}

def validator_node(state: AgentState) -> AgentState:
    data = state.get("extracted_data")
    if data is None:
        return {**state, "validated_result": None,
                "errors": state["errors"] + ["No data to validate"], "status": "failed"}
    try:
        validated = ExtractionResult.model_validate(data)
        logger.info("Validation passed")
        return {**state, "validated_result": validated, "status": "storing"}
    except ValidationError as e:
        msgs = [f"{err['loc']}: {err['msg']}" for err in e.errors()]
        logger.warning("Validation failed: %s", msgs)
        return {**state, "validated_result": None,
                "errors": state["errors"] + msgs, "status": "failed"}

def storage_node(state: AgentState, collection) -> AgentState:
    try:
        doc    = state["validated_result"].model_dump()
        result = collection.insert_one(doc)
        logger.info("Stored _id: %s", result.inserted_id)
        return {**state, "status": "done"}
    except Exception as e:
        logger.error("Storage failed: %s", e)
        return {**state, "errors": state["errors"] + [f"Storage error: {e}"], "status": "failed"}

def error_handler_node(state: AgentState) -> AgentState:
    retry_count = state["retry_count"]
    logger.warning("Error handler — retry %d/%d", retry_count + 1, MAX_RETRIES)
    if retry_count < MAX_RETRIES:
        return {**state, "retry_count": retry_count + 1,
                "extracted_data": None, "validated_result": None, "status": "extracting"}
    logger.error("Max retries reached.")
    return {**state, "status": "failed"}
