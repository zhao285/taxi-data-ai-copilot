"""Pydantic request/response schemas for the v0.7 FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class AskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=300,
        description="口语化中文问题，例如：哪个小时的订单量最高？",
    )
    top_k: int = Field(
        default=3,
        ge=0,
        le=5,
        description="要注入 Prompt 的指标卡数量；0 表示关闭检索增强。",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("问题至少需要 2 个字符")
        return value


class MetricHit(BaseModel):
    id: str
    title: str
    score: float
    base_score: float | None = None
    definition: str = ""
    caveats: list[str] = Field(default_factory=list)


class AskResponse(BaseModel):
    request_id: str
    type: Literal["sql", "clarify", "invalid"]
    answer: str | None = None
    sql: str | None = None
    message: str | None = None
    grounded: bool | None = None
    ungrounded_numbers: list[float] = Field(default_factory=list)
    error: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count: int = 0
    retrieval: list[MetricHit] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    model: str | None = None
    usage: dict[str, Any] | None = None


class MetricsSearchResponse(BaseModel):
    question: str
    top_k: int
    results: list[MetricHit]


class FeedbackRequest(BaseModel):
    request_id: str = Field(..., min_length=4, max_length=64)
    helpful: bool = Field(..., description="这条回答是否有用？")
    comment: str | None = Field(
        default=None,
        max_length=500,
        description="可选备注，例如为什么没用或还缺什么。",
    )

    @field_validator("request_id")
    @classmethod
    def strip_request_id(cls, value: str) -> str:
        return value.strip()


class FeedbackResponse(BaseModel):
    request_id: str
    helpful: bool
    comment: str | None = None
    created_at: str
    updated_at: str


class FeedbackStatsResponse(BaseModel):
    total: int
    helpful: int
    unhelpful: int
    helpful_rate: float | None = None


class KnowledgeHit(BaseModel):
    citation_id: str
    rank: int
    score: float
    backend: str
    chunk_id: str
    doc_id: str
    source: str
    title: str
    heading: str
    text: str
    dense_score: float | None = None
    lexical_score: float | None = None
    dense_rank: int | None = None
    lexical_rank: int | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    feature_score: float | None = None
    rerank_backend: str | None = None


class KnowledgeSearchResponse(BaseModel):
    question: str
    top_k: int
    backend: str
    results: list[KnowledgeHit] = Field(default_factory=list)


class AgentAskRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=300,
        description="需要 Agent 多步分析的问题",
    )
    max_steps: int = Field(
        default=6,
        ge=1,
        le=10,
        description="Agent 最多调用模型的轮数",
    )
    session_id: str | None = Field(
        default=None,
        max_length=80,
        description="多轮会话 id；不传则自动创建并返回，下一轮带上即可延续上下文",
    )
    memory_turns: int = Field(
        default=3,
        ge=0,
        le=6,
        description="最多带入最近几轮会话记忆",
    )

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("问题至少需要 2 个字符")
        return value


class ClaimAudit(BaseModel):
    claim_count: int = 0
    numeric_claims: int = 0
    numeric_claims_supported: int = 0
    numeric_support_rate: float | None = None
    ungrounded_numeric_claims: list[dict[str, Any]] = Field(default_factory=list)
    cited_claims: int = 0
    invalid_citation_claims: int = 0
    weak_citation_claims: int = 0
    mean_citation_overlap: float | None = None
    recommendation_claims: int = 0
    uncited_recommendations: int = 0
    supported_claims: int = 0
    weak_citation_threshold: float = 0.08
    claims: list[dict[str, Any]] = Field(default_factory=list)


class CitationRepair(BaseModel):
    attempted: bool = False
    accepted: bool = False
    before_uncited: int | None = None
    after_uncited: int | None = None


class AgentAskResponse(BaseModel):
    request_id: str
    answer: str | None = None
    grounded: bool | None = None
    ungrounded_numbers: list[float] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    retrieval: list[MetricHit] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)
    model: str | None = None
    usage: dict[str, Any] | None = None
    steps: int = 0
    error: str | None = None
    session_id: str | None = None
    memory_used: int = 0
    memory_saved: bool = False
    knowledge: list[KnowledgeHit] = Field(default_factory=list)
    knowledge_backend: str | None = None
    citations_used: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    claim_audit: ClaimAudit | None = None
    citation_repair: CitationRepair | None = None
    workflow_trace: list[str] = Field(default_factory=list)
    engine: str = "langgraph"


class SessionTurn(BaseModel):
    id: int
    session_id: str
    request_id: str | None = None
    question: str
    answer: str
    grounded: bool | None = None
    knowledge_ids: list[str] = Field(default_factory=list)
    created_at: str


class SessionResponse(BaseModel):
    session_id: str
    count: int
    turns: list[SessionTurn] = Field(default_factory=list)


class WorkflowInfoResponse(BaseModel):
    engine: str = "langgraph"
    nodes: list[str] = Field(default_factory=list)
    mermaid: str = ""
