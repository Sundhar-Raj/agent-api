from pydantic import BaseModel, Field, field_validator
from typing import Optional, List, Dict

class BasicInfo(BaseModel):
    name:  Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    date:  Optional[str] = None

class Content(BaseModel):
    raw_text:     str
    cleaned_text: Optional[str] = None
    summary:      Optional[str] = None

class Classification(BaseModel):
    intent:   Optional[str] = None
    category: Optional[str] = None
    urgency:  Optional[str] = None

class ExtractionResult(BaseModel):
    basic_info:       BasicInfo
    content:          Content
    classification:   Classification
    custom_flags:     List[str]                = Field(default_factory=list)
    entities:         Dict[str, Optional[str]]           = Field(default_factory=dict)
    metadata:         Dict[str, Optional[str]] = Field(default_factory=dict)
    confidence_score: Optional[float]          = None

    @field_validator("custom_flags", mode="before")
    @classmethod
    def fix_flags(cls, v):    return v or []

    @field_validator("entities", mode="before")
    @classmethod
    def fix_entities(cls, v): return v or {}

    @field_validator("metadata", mode="before")
    @classmethod
    def fix_metadata(cls, v): return v or {}
