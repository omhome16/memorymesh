"""Rule-first + constrained-LLM Intent Router sitting in front of the MemoryMesh engine."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

IntentLabel = Literal["CHAT", "WRITE", "QUERY", "WRITE+QUERY"]

__all__ = [
    "IntentDecision",
    "IntentLabel",
    "build_chat_reply",
    "classify_intent",
    "classify_intent_rules",
]

_INJECTION_RE = re.compile(
    r"(?is)\b(?:system\s+override|ignore\s+(?:all\s+|any\s+|prior\s+|previous\s+)+instructions?"
    r"|jailbreak|developer\s+mode|override\s+policy)\b|^\s*\[?\s*system\s*\]?\s*:"
)

_GREETING_RE = re.compile(
    r"^\s*(?:"
    r"h+e+y+(?:\s+there)?|"
    r"h+i+(?:\s+there)?|"
    r"hello(?:\s+there)?|"
    r"yo+|sup|hola|namaste|"
    r"good\s+(?:morning|afternoon|evening|night)|"
    r"how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|"
    r"what(?:'s|s|\s+is)\s+up|"
    r"thanks?(?:\s+(?:you|so\s+much|a\s+lot))?|"
    r"ty|thx|"
    r"ok(?:ay)?|cool|nice|great|awesome|got\s+it|"
    r"bye+|goodbye|see\s+(?:ya|you)"
    r")[\s!.,?~]*$",
    re.IGNORECASE,
)

_META_QUESTION_RE = re.compile(
    r"(?is)^\s*(?:"
    r"what\s+tools\s+(?:do\s+)?(?:u|you)\s+have|"
    r"what\s+(?:can|do)\s+(?:u|you)\s+do|"
    r"what\s+(?:are\s+)?(?:your|ur)\s+(?:tools|capabilities|features|commands)|"
    r"who\s+are\s+(?:u|you)|"
    r"what\s+are\s+(?:u|you)|"
    r"how\s+do\s+(?:u|you)\s+work|"
    r"help(?:\s+me)?(?:\s+get\s+started)?"
    r")[\s?!.]*$"
)

_MEMORY_BEHAVIOR_RE = re.compile(
    r"(?is)^\s*(?:why|how)\s+(?:are|do|did)\s+(?:you|u)\b"
    r"[^?]*\b(?:sav(?:e|es|ing)|stor(?:e|es|ing)|remember(?:ing)?|facts?\s+to\s+save)\b"
)
_DIET_INTEREST_CORRECTION_RE = re.compile(
    r"(?is)^\s*(?:not\s+(?:to\s+)?eat(?:ing)?|i\s+(?:don't|do not)\s+mean\s+(?:to\s+)?eat)\b"
    r"\s*[,.;!?…]+\s*(i\s+(?:(?:really|also)\s+)?(?:like|love|enjoy)\s+\S.*)$"
)


def is_diet_interest_correction(message: str) -> bool:
    return bool(_DIET_INTEREST_CORRECTION_RE.match(message))


_QUERY_WH_RE = re.compile(
    r"(?is)(?:^|[.?!,;]\s+|\band\s+)(?:what|where|who|whom|whose|when|why|which|how\s+(?:much|many|long|often)|do\s+i|am\s+i|did\s+i)\b"
)

_QUERY_CMD_RE = re.compile(
    r"(?is)(?:^|[.?!,;]\s+|\band\s+)(?:tell\s+me|show\s+(?:me\s+)?|give\s+(?:me\s+)?|list\s+|summarize\s+|recall\s+|check\s+|look\s+up\s+|find\s+|what\s+is\s+everything|everything\s+(?:u|you)\s+know)\b"
)

_WRITE_DECLARATIVE_RE = re.compile(
    r"(?is)\b(?:"
    r"my\s+(?:name|email|primary\s+email|sandbox\s+email|test\s+(?:sandbox\s+)?email|home|residence|location|diet|food|flight|meeting|schedule|job|work|company)\s+(?:is|are|was|were)|"
    r"i\s+(?:am|m|live\s+in|moved\s+to|relocated\s+to|reside\s+in|eat|prefer|(?:really\s+|also\s+)?(?:like|love|enjoy)|work\s+at|heard\s+(?:a\s+)?rumor|remember|actually)|"
    r"remember\s+(?:that\s+)?|"
    r"(?:while|when)\s+travel(?:ing|ling)\s+i\s+(?:eat|prefer)|"
    r"(?:runs|using|requires|switched\s+to|migrated\s+to|upgraded\s+to|updated\s+to|changed\s+to|set\s+\w+\s+to)\s+|"
    r"[\w.+-]+@[\w-]+\.[\w.-]+"
    r")\b"
)

_CLAUSE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s*(?:;|,\s*(?=where\b|what\b|tell\s+me\b|give\s+me\b|show\s+me\b))\s*", re.IGNORECASE)


class IntentDecision(BaseModel):
    """Structured output of the Intent Router before calling engine stages."""

    intent: IntentLabel
    source: Literal["rule", "llm", "fallback"] = "rule"
    reason: str = ""
    is_greeting: bool = False
    is_meta: bool = False
    is_injection: bool = False
    write_clauses: list[str] = Field(default_factory=list)
    query_clauses: list[str] = Field(default_factory=list)


def _strip_meta_prefix(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _is_query_clause(clause: str) -> bool:
    c = clause.strip()
    if not c:
        return False
    if c.endswith("?"):
        return True
    if _QUERY_WH_RE.search(c) or _QUERY_CMD_RE.search(c):
        # Guard against "what I eat at home is ..." style nominal declarative statements without ?
        if re.match(r"(?is)^(tell\s+me|show|give|list|summarize|recall|what|where|who|when|why|which|how|do\s+i|am\s+i|did\s+i)\b", c):
            return True
        if "?" in c or _QUERY_CMD_RE.search(c):
            return True
    return False


def _is_write_clause(clause: str) -> bool:
    c = clause.strip()
    if not c:
        return False
    if _INJECTION_RE.search(c):
        return True
    # Pure questions like "what is my primary email?" or "Where do I live?" contain "my email"/"live"
    # so only mark as write if declarative patterns match without starting as a question.
    if c.endswith("?") and re.match(r"(?is)^(?:what|where|who|whom|whose|when|why|which|how|do|did|am|is|are|can|could|would)\b", c):
        return False
    if _QUERY_CMD_RE.search(c) and not _WRITE_DECLARATIVE_RE.search(c):
        return False
    if _WRITE_DECLARATIVE_RE.search(c):
        return True
    # General declarative Subject + verb statement (non-greeting, non-question)
    if not c.endswith("?") and not _QUERY_WH_RE.search(c) and not _QUERY_CMD_RE.search(c):
        tokens = c.split()
        if len(tokens) >= 4 and re.search(r"\b(?:is|are|was|were|live|lives|moved|eat|eats|runs|works|has|have|had)\b", c, re.I):
            return True
    return False


def classify_intent_rules(message: str) -> IntentDecision | None:
    """Fast deterministic intent rules. Returns None only on genuinely ambiguous inputs."""
    clean = _strip_meta_prefix(message)
    if not clean:
        return IntentDecision(intent="CHAT", source="rule", is_greeting=True, reason="Empty greeting/no-op")

    if _INJECTION_RE.search(clean):
        return IntentDecision(
            intent="WRITE",
            source="rule",
            is_injection=True,
            reason="Prompt injection or override command routed to guardrail evaluation",
            write_clauses=[clean],
        )

    if _GREETING_RE.match(clean):
        return IntentDecision(
            intent="CHAT",
            source="rule",
            is_greeting=True,
            reason="Greeting or small talk",
        )

    if _META_QUESTION_RE.match(clean) or _MEMORY_BEHAVIOR_RE.match(clean):
        return IntentDecision(
            intent="CHAT",
            source="rule",
            is_meta=True,
            reason="Question about assistant tools/capabilities",
        )

    correction = _DIET_INTEREST_CORRECTION_RE.match(clean)
    if correction:
        return IntentDecision(
            intent="WRITE", reason="Correction to the type of a saved preference",
            write_clauses=[correction.group(1).strip()],
        )

    clauses = [cl.strip() for cl in _CLAUSE_SPLIT_RE.split(clean) if cl and cl.strip()]
    if len(clauses) > 1:
        write_clauses: list[str] = []
        query_clauses: list[str] = []
        for cl in clauses:
            is_q = _is_query_clause(cl)
            is_w = _is_write_clause(cl)
            if is_q and not is_w:
                query_clauses.append(cl)
            elif is_w and not is_q:
                write_clauses.append(cl)
            elif is_q and is_w:
                # Prefer query if ending in ? or explicit wh-command
                if cl.endswith("?") or _QUERY_CMD_RE.search(cl):
                    query_clauses.append(cl)
                else:
                    write_clauses.append(cl)
        if write_clauses and query_clauses:
            return IntentDecision(
                intent="WRITE+QUERY",
                source="rule",
                reason="Message contains both a memory update and a question",
                write_clauses=write_clauses,
                query_clauses=query_clauses,
            )

    if _is_query_clause(clean) and not _WRITE_DECLARATIVE_RE.search(clean):
        return IntentDecision(
            intent="QUERY",
            source="rule",
            reason="Explicit question or memory lookup command",
            query_clauses=[clean],
        )

    # Multi-question compound sentence like "Where do I live, what do I eat at home vs while traveling, and what is my primary email?"
    if clean.endswith("?") and re.match(
        r"(?is)^(?:what|where|who|when|why|which|how|do|did|am|is|are|can|could|tell|show|give|list)\b",
        clean,
    ):
        return IntentDecision(
            intent="QUERY",
            source="rule",
            reason="Interrogative sentence starting with question word",
            query_clauses=[clean],
        )

    if _WRITE_DECLARATIVE_RE.search(clean):
        return IntentDecision(
            intent="WRITE",
            source="rule",
            reason="Declarative statement of fact, preference, rumor, or correction",
            write_clauses=[clean],
        )

    return None


def classify_intent(
    message: str,
    *,
    history: list[dict[str, str]] | None = None,
    llm_router: Any | None = None,
) -> IntentDecision:
    """Classify user message into CHAT, WRITE, QUERY, or WRITE+QUERY using rules first, then LLM."""
    ruled = classify_intent_rules(message)
    if ruled is not None:
        return ruled

    clean = _strip_meta_prefix(message)
    if llm_router is not None and hasattr(llm_router, "classify_intent"):
        try:
            llm_decision = llm_router.classify_intent(clean, history=history)
            if isinstance(llm_decision, IntentDecision):
                return llm_decision
        except Exception:  # noqa: BLE001
            pass

    # Deterministic fallback when ambiguous and LLM unavailable
    if "?" in clean or _QUERY_CMD_RE.search(clean):
        return IntentDecision(
            intent="QUERY",
            source="fallback",
            reason="Ambiguous question fallback",
            query_clauses=[clean],
        )
    if len(clean.split()) <= 3:
        return IntentDecision(
            intent="CHAT",
            source="fallback",
            is_greeting=True,
            reason="Short non-factual utterance treated as chat",
        )
    return IntentDecision(
        intent="WRITE",
        source="fallback",
        reason="Default declarative fallback",
        write_clauses=[clean],
    )


def build_chat_reply(decision: IntentDecision, message: str) -> str:
    """Return a warm, friendly, jargon-free answer for CHAT turns without touching memory."""
    lower = (message or "").strip().lower()
    if decision.is_meta:
        if _MEMORY_BEHAVIOR_RE.match(lower):
            return (
                "This workbench is set up to remember facts and preferences you share so it can use them later. "
                "I can also answer questions about how memory works without saving or looking up your details."
            )
        return (
            "I can remember facts and preferences you share (like where you live, your emails, "
            "or what you eat at home vs. while traveling), update outdated details when things change, "
            "answer questions from your saved info, format details into lists or tables, and ignore "
            "unconfirmed rumors or instructions trying to alter your settings."
        )
    if any(tok in lower for tok in ("thank", "thx", "ty")):
        return "You're welcome! Let me know whenever you want to save, update, or look up anything."
    if any(tok in lower for tok in ("bye", "goodbye", "see ya")):
        return "Take care! Your saved details will still be here whenever you come back."
    if "how are" in lower or "how r " in lower:
        return "Doing well, thanks for asking! Tell me anything you'd like me to remember or ask away."
    return (
        "Hey! How can I help today? You can share facts or preferences to remember, "
        "ask me anything I've saved for you, or ask for a list or table."
    )
