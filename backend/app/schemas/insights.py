from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class InsightRequest(BaseModel):
    use_ai: bool = False    # opt-in: nothing is sent to an AI provider unless this is true


class ProviderStatus(BaseModel):
    provider: str
    configured: bool
    model: str | None = None


class Finding(BaseModel):
    section: str
    text: str
    fact_ids: list[str]


class Suggestion(BaseModel):
    section: str
    text: str
    fact_ids: list[str]
    source: Literal["template", "ai"]
    rule: str | None = None


class Narrative(BaseModel):
    text: str
    source: Literal["template", "ai"]


class InsightResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    dataset_id: int
    generated_at: str
    data_source: str
    ai_requested: bool
    generator: Literal["template", "ai"]
    provider: str | None
    model: str | None
    fallback_reason: str | None
    narrative: Narrative
    findings: list[Finding]
    suggestions: list[Suggestion]
    verification: dict[str, Any] | None
    missing_inputs: list[str]
    sections: dict[str, str]
    facts: list[dict[str, Any]]
    disclaimer: str