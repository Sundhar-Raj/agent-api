from typing import TypedDict, Optional
from validate import ExtractionResult

class AgentState(TypedDict):
    raw_input:        str
    plan:             Optional[dict]
    extracted_data:   Optional[dict]
    validated_result: Optional[ExtractionResult]
    errors:           list[str]
    retry_count:      int
    status:           str  # planning | extracting | validating | storing | done | failed
