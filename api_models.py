"""Pydantic request/response schemas for the v0.4 FastAPI service."""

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

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("问题至少需要 2 个字符")
        return value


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
