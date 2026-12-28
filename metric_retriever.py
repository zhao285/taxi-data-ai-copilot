"""Lightweight metric-card retrieval for Text-to-SQL prompts.

The project has a small, auditable knowledge base of metric definitions,
SQL conventions and boundary rules (``knowledge/metric_cards.json``).
This module ranks those cards against a Chinese question with TF-IDF
(character n-grams) and cosine similarity.  It is deliberately local and
deterministic: no embedding service, no external vector database and no
API key are required.

The retrieved cards are appended to the SQL-generation prompt as
"metric context".  This is a small retrieval-augmented generation (RAG)
step: retrieval narrows what definitions the model sees; generation still
has to write a SELECT query against the real SQLite table.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).resolve().parent
CARDS_FILE = ROOT / "knowledge" / "metric_cards.json"

# A few high-precision boundary phrases should not lose to a lexical match
# on "时段/订单".  Example: "昨天哪个时段订单最多？" must retrieve the
# data-coverage card because "昨天" is outside the dataset.  These rules are
# deliberately tiny and inspectable; all other ranking remains TF-IDF.
BOUNDARY_RULES: tuple[tuple[str, tuple[str, ...], float], ...] = (
    ("data_scope", ("昨天", "今天", "现在", "目前", "当前", "哈尔滨", "真实市场", "真实城市"), 0.16),
    ("advice_boundary", ("提升收入", "怎么提升", "应该怎么做", "怎么优化", "如何提升", "经营建议"), 0.12),
)


def load_metric_cards(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the JSON metric cards; fail loudly if the knowledge base is broken."""
    cards_path = path or CARDS_FILE
    cards = json.loads(cards_path.read_text(encoding="utf-8"))
    if not isinstance(cards, list) or not cards:
        raise ValueError("metric_cards.json must contain a non-empty list")
    required = {"id", "title", "aliases", "definition", "sql_rule", "caveats", "keywords"}
    for card in cards:
        missing = required - set(card)
        if missing:
            raise ValueError(f"metric card {card.get('id')!r} is missing {sorted(missing)}")
    return cards


def _card_text(card: dict[str, Any]) -> str:
    """Build the searchable document for one card."""
    parts = [
        card["title"],
        "；".join(card.get("aliases", [])),
        card.get("definition", ""),
        card.get("sql_rule", ""),
        "；".join(card.get("caveats", [])),
        "；".join(card.get("keywords", [])),
    ]
    return "\n".join(str(part) for part in parts if part)


class MetricRetriever:
    """TF-IDF + cosine similarity retriever over the metric-card catalogue."""

    def __init__(self, cards: list[dict[str, Any]] | None = None):
        self.cards = cards if cards is not None else load_metric_cards()
        self._by_id = {card["id"]: card for card in self.cards}
        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(2, 4),
            sublinear_tf=True,
            norm="l2",
        )
        self.matrix = self.vectorizer.fit_transform([_card_text(c) for c in self.cards])

    def search(self, question: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Return the top-k metric cards with cosine scores (0–1)."""
        question = (question or "").strip()
        if not question or top_k <= 0:
            return []
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix).ravel().astype(float)
        base_scores = scores.copy()
        for card_id, triggers, boost in BOUNDARY_RULES:
            if any(trigger in question for trigger in triggers):
                index = next((i for i, card in enumerate(self.cards) if card["id"] == card_id), None)
                if index is not None:
                    scores[index] += boost
        ranked = sorted(range(len(self.cards)), key=lambda i: (-scores[i], i))[:top_k]
        hits: list[dict[str, Any]] = []
        for index in ranked:
            score = float(scores[index])
            if score <= 0 and float(base_scores[index]) <= 0:
                continue
            card = dict(self.cards[index])
            card["score"] = round(score, 4)
            card["base_score"] = round(float(base_scores[index]), 4)
            hits.append(card)
        return hits


@lru_cache(maxsize=1)
def get_retriever() -> MetricRetriever:
    """Build the retriever once per process."""
    return MetricRetriever()


def search_metrics(question: str, top_k: int = 3) -> list[dict[str, Any]]:
    """Convenience wrapper used by the assistant, API and retrieval eval."""
    return get_retriever().search(question, top_k=top_k)


def format_metric_context(hits: list[dict[str, Any]]) -> str:
    """Turn retrieved cards into a compact prompt block.

    Only metric definitions and guardrails are copied here; no data values
    or answers are injected.  The model still must produce a SQL query and
    the app checks/executes it against SQLite.
    """
    if not hits:
        return ""
    lines = ["以下指标卡由检索器选出，仅用于统一口径；不要编造未在数据中的字段或事实。"]
    for index, card in enumerate(hits, start=1):
        lines.append(f"[{index}] {card['title']}（{card['id']}，相似度 {card['score']:.2f}）")
        lines.append(f"定义：{card.get('definition', '')}")
        if card.get("sql_rule"):
            lines.append(f"SQL/口径：{card['sql_rule']}")
        if card.get("caveats"):
            lines.append("注意：" + "；".join(card["caveats"]))
    return "\n".join(lines)


def build_metric_context(question: str, top_k: int = 3) -> tuple[str, list[dict[str, Any]]]:
    """Return (prompt context, ranked card metadata) for a question."""
    hits = search_metrics(question, top_k=top_k)
    return format_metric_context(hits), hits


def retrieval_metadata(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A compact, JSON-friendly view for API responses/logs."""
    return [
        {
            "id": card["id"],
            "title": card["title"],
            "score": card["score"],
            "base_score": card.get("base_score", card["score"]),
            "definition": card.get("definition", ""),
            "caveats": card.get("caveats", []),
        }
        for card in hits
    ]
