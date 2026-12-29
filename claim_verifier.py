"""Sentence-level provenance audit for Agent answers (heuristic, not NLI).

The existing groundedness check verifies numbers against SQL result tables,
while citations verify that a cited [K#] exists in the retrieved SOP.  This
module adds a finer view: it splits the final answer into sentences, and for
each numeric / SOP / recommendation claim reports:

- which numbers it contains and whether they are grounded;
- which [K#] citations it carries and whether those ids are valid;
- rough lexical support between the claim and the cited SOP chunk.

It is intentionally deterministic and explainable.  A low lexical overlap is
a review flag, not proof that the claim is unsupported; a high overlap is not
proof of semantic entailment.
"""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from answer_layer import _strip_date_tokens, extract_numbers, find_ungrounded_numbers_many


_CITATION_RE = re.compile(r"\[K(\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])\s*|\n+")
_RECOMMENDATION_RE = re.compile(
    r"建议|应该|应当|需要|可以|可考虑|优先|下一步|试验|试点|尝试|观察|复测|排查|诊断|"
    r"调整|放宽|建立|设置|加入|增加|作为对照|做对照|对照观察"
)
_DESCRIPTIVE_PREFIX_RE = re.compile(
    r"^(?:以下(?:是|为)|作为对照|数据中没有|数据显示|从数据看)"
)
_MARKDOWN_PREFIX_RE = re.compile(r"^\s*(?:[-*+]\s+|\d+[.、)]\s*|#{1,6}\s*)")
_WEAK_CITATION_THRESHOLD = 0.08


def _clean_markdown(text: str) -> str:
    text = _MARKDOWN_PREFIX_RE.sub("", (text or "").strip())
    text = text.replace("**", "").replace("`", "")
    return text.strip()


def _is_heading(raw: str, clean: str) -> bool:
    stripped = (raw or "").strip()
    if stripped.startswith("#"):
        return True
    if re.fullmatch(r"\*\*[^*]{1,40}\*\*", stripped):
        return True
    if clean.endswith(("：", ":")):
        return True
    if (
        len(clean) <= 28
        and not re.search(r"[。！？!?；;]$", clean)
        and re.search(r"(限制|试验方向|下一步|建议|关键发现|结论)$", clean)
    ):
        return True
    return False


def _is_question(text: str) -> bool:
    stripped = text.strip()
    if stripped.endswith(("？", "?")):
        return True
    return bool(re.match(r"^(需要我|要不要我|是否需要|我是否需要|需要继续)", stripped))


def _bigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "")
    if len(cleaned) < 2:
        return set(cleaned)
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _citation_overlap(claim_body: str, hit: dict[str, Any]) -> float:
    claim_grams = _bigrams(claim_body)
    if not claim_grams:
        return 0.0
    hit_text = f"{hit.get('title', '')} {hit.get('heading', '')} {hit.get('text', '')}"
    hit_grams = _bigrams(hit_text)
    return round(len(claim_grams & hit_grams) / len(claim_grams), 4)


def audit_claims(
    answer: str,
    result_frames: list[pd.DataFrame],
    knowledge_hits: list[dict[str, Any]] | None = None,
    *,
    question: str = "",
    retrieval_hits: list[dict[str, Any]] | None = None,
    extra_texts: list[str] | None = None,
) -> dict[str, Any]:
    """Return a compact, JSON-serialisable claim/citation audit."""
    knowledge_hits = knowledge_hits or []
    by_citation = {hit.get("citation_id"): hit for hit in knowledge_hits if hit.get("citation_id")}
    if extra_texts is None:
        extra_texts = []
        for hit in retrieval_hits or []:
            extra_texts.append(str(hit.get("definition", "")))
            extra_texts.extend(str(item) for item in (hit.get("caveats") or []))
        for hit in knowledge_hits:
            extra_texts.extend(
                [str(hit.get("title", "")), str(hit.get("heading", "")), str(hit.get("text", ""))]
            )

    # Models often put citations after the sentence punctuation ("……。[K1]").
    # Move trailing citation tags before the punctuation so the sentence split
    # keeps them with the claim they support.
    normalized_answer = re.sub(
        r"([。！？!?；;])((?:\s*\[K\d+\])+)",
        r"\2\1",
        answer or "",
    )
    claims: list[dict[str, Any]] = []
    for raw in _SENTENCE_SPLIT_RE.split(normalized_answer):
        clean = _clean_markdown(raw)
        if len(clean) < 6:
            continue
        if set(clean) <= {"|", "-", ":", " "}:
            continue
        if _is_heading(raw, clean) or _is_question(clean):
            continue
        citations = sorted({f"K{number}" for number in _CITATION_RE.findall(clean)})
        body = _CITATION_RE.sub("", clean).strip()
        numbers = extract_numbers(_strip_date_tokens(body))
        ungrounded: list[float] = []
        if numbers:
            ungrounded = find_ungrounded_numbers_many(
                question, result_frames, body, extra_texts=extra_texts
            )
        invalid_citations = [cid for cid in citations if cid not in by_citation]
        overlaps = {
            cid: _citation_overlap(body, by_citation[cid])
            for cid in citations
            if cid in by_citation
        }
        is_recommendation = bool(_RECOMMENDATION_RE.search(body)) and not bool(
            _DESCRIPTIVE_PREFIX_RE.search(body)
        )
        if numbers:
            kind = "numeric"
        elif citations:
            kind = "sop_claim"
        elif is_recommendation:
            kind = "recommendation"
        else:
            continue
        mean_overlap = round(sum(overlaps.values()) / len(overlaps), 4) if overlaps else None
        weak = bool(overlaps and mean_overlap is not None and mean_overlap < _WEAK_CITATION_THRESHOLD)
        if kind == "numeric":
            supported = not ungrounded
        elif kind == "sop_claim":
            supported = bool(overlaps) and not weak and not invalid_citations
        else:
            supported = bool(citations) and not weak and not invalid_citations
        claims.append(
            {
                "index": len(claims) + 1,
                "text": clean[:260],
                "kind": kind,
                "is_recommendation": is_recommendation,
                "numbers": numbers,
                "ungrounded_numbers": ungrounded,
                "citations": citations,
                "invalid_citations": invalid_citations,
                "citation_overlaps": overlaps,
                "mean_citation_overlap": mean_overlap,
                "weak_citation": weak,
                "supported": bool(supported),
            }
        )

    numeric_claims = [claim for claim in claims if claim["kind"] == "numeric"]
    cited_claims = [claim for claim in claims if claim["citations"]]
    recommendation_claims = [claim for claim in claims if claim.get("is_recommendation")]
    overlaps = [
        claim["mean_citation_overlap"]
        for claim in cited_claims
        if claim["mean_citation_overlap"] is not None
    ]
    return {
        "claim_count": len(claims),
        "numeric_claims": len(numeric_claims),
        "numeric_claims_supported": sum(1 for claim in numeric_claims if not claim["ungrounded_numbers"]),
        "numeric_support_rate": (
            round(
                sum(1 for claim in numeric_claims if not claim["ungrounded_numbers"])
                / len(numeric_claims),
                4,
            )
            if numeric_claims
            else None
        ),
        "ungrounded_numeric_claims": [
            {"text": claim["text"], "numbers": claim["ungrounded_numbers"]}
            for claim in numeric_claims
            if claim["ungrounded_numbers"]
        ],
        "cited_claims": len(cited_claims),
        "invalid_citation_claims": sum(1 for claim in cited_claims if claim["invalid_citations"]),
        "weak_citation_claims": sum(1 for claim in cited_claims if claim["weak_citation"]),
        "mean_citation_overlap": round(sum(overlaps) / len(overlaps), 4) if overlaps else None,
        "recommendation_claims": len(recommendation_claims),
        "uncited_recommendations": sum(1 for claim in recommendation_claims if not claim["citations"]),
        "supported_claims": sum(1 for claim in claims if claim["supported"]),
        "weak_citation_threshold": _WEAK_CITATION_THRESHOLD,
        "claims": claims,
    }
