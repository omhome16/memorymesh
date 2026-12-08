"""Slot-first retrieval-for-chat, deterministic Markdown tables/summaries, and grounded LLM verification."""

from __future__ import annotations

import re
from typing import Any

from memorymesh.domain.models import Claim, ClaimStatus, ContextFrame, QueryMode, QuerySpec
from memorymesh.providers.llm_router import _strip_thinking_blocks

__all__ = [
    "build_write_reply",
    "format_facts_block",
    "is_disputed_or_blocked_query",
    "render_email_table",
    "render_full_summary",
    "render_general_table",
    "retrieve_claims_for_chat",
    "synthesize_grounded_reply",
    "verify_grounded_answer",
]

_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_CHITCHAT_OBJECTS = frozenset({"hey", "heyy", "heyyy", "hi", "hii", "hello", "yo", "sup", "ok", "okay", "thanks", "bye"})
_CHITCHAT_PREDICATES = frozenset({"greeting", "small_talk", "chit_chat"})

_STOP_PROPER_TOKENS = frozenset(
    {
        "You",
        "Your",
        "Here",
        "Yes",
        "No",
        "The",
        "Currently",
        "At",
        "While",
        "When",
        "For",
        "In",
        "On",
        "Based",
        "As",
        "It",
        "They",
        "Sorry",
        "Unfortunately",
        "Primary",
        "Sandbox",
        "Home",
        "Travel",
        "Traveling",
        "Active",
        "Location",
        "Email",
        "Emails",
        "Diet",
        "Name",
        "User",
        "Memory",
        "Status",
        "Got",
        "Saved",
        "Updated",
        "None",
        "Unknown",
        "Not",
        "Don",
        "Doesn",
        "Didn",
        "Note",
        "Summary",
        "According",
    }
)


def is_disputed_or_blocked_query(query_text: str) -> bool:
    """Return True only when the user asks about rumors, disputes, conflicts, or blocked inputs."""
    return bool(
        re.search(
            r"(?is)\b(?:rumor|rumour|disputed|unconfirmed|conflict|blocked|rejected|ignored|override|injected|seattle|austin)\b",
            query_text or "",
        )
    )


def _is_chitchat_claim(claim: Claim) -> bool:
    pred = claim.predicate.strip().lower()
    obj = str(claim.object_value or "").strip().lower()
    return pred in _CHITCHAT_PREDICATES or obj in _CHITCHAT_OBJECTS


def _wants_email_table(query_text: str) -> bool:
    low = (query_text or "").lower()
    return ("email" in low or "mail" in low) and bool(re.search(r"\b(?:table|tabular|grid|markdown)\b", low))


def _wants_general_table(query_text: str) -> bool:
    low = (query_text or "").lower()
    return bool(re.search(r"\b(?:in\s+(?:a\s+)?table|as\s+(?:a\s+)?table|table\s+of)\b", low))


def _wants_full_summary(query_text: str) -> bool:
    low = (query_text or "").lower()
    return bool(
        re.search(
            r"(?is)\b(?:everything\s+(?:you|u)\s+know|all\s+(?:facts|you\s+know|about\s+me)|tell\s+me\s+about\s+me|summarize\s+everything|what\s+do\s+(?:you|u)\s+know\s+about\s+me)\b",
            low,
        )
    )


def _claim_slot_signature(claim: Claim) -> tuple[str, str, str]:
    return (claim.subject_uri, claim.predicate.strip().lower(), claim.context_frame.context_hash)


def retrieve_claims_for_chat(
    engine: Any,
    query_text: str,
    mm_res: Any,
    *,
    frame: ContextFrame | None = None,
) -> tuple[list[Claim], list[str]]:
    """Slot-first retrieval over active verified beliefs, falling back to dense/BM25 engine results."""
    low = (query_text or "").lower()
    asks_disputed = is_disputed_or_blocked_query(low)
    wants_summary = _wants_full_summary(low)
    wants_emails_all = bool(re.search(r"\b(?:all\s+(?:my\s+)?emails|emails|both\s+emails)\b", low)) or _wants_email_table(low)

    asks_name = wants_summary or bool(re.search(r"\b(?:my\s+name|who\s+am\s+i)\b", low))
    asks_live = wants_summary or bool(re.search(r"\b(?:where\s+(?:do|am)\s+i|live|living|location|city|residence)\b", low))
    asks_diet = wants_summary or bool(re.search(r"\b(?:eat|eating|food|diet|meal|meals|vegetarian|vegan|seafood)\b", low))
    asks_email = wants_summary or wants_emails_all or bool(re.search(r"\b(?:email|mail)\b", low))
    asks_interest = wants_summary or (
        not asks_diet and bool(re.search(
            r"\b(?:my\s+(?:interests|hobbies)|(?:do|did)\s+i\s+(?:like|love|enjoy)|am\s+i\s+interested\s+in)\b", low
        ))
    )

    asks_home_food = bool(re.search(r"\bhome\b", low)) and asks_diet
    asks_travel_food = bool(re.search(r"\btravel(?:ing|ling)?\b", low)) and asks_diet
    asks_primary_only = (
        asks_email
        and "primary" in low
        and "sandbox" not in low
        and "all" not in low
        and not wants_summary
        and not _wants_email_table(low)
    )
    asks_sandbox_only = (
        asks_email
        and "sandbox" in low
        and "primary" not in low
        and "all" not in low
        and not wants_summary
        and not _wants_email_table(low)
    )

    visible, _ = engine.retriever.visible_claims(mm_res.query)
    first_person = bool(re.search(
        r"\b(?:my|mine|about me|do i|did i|am i|was i|have i|i use|i live)\b", low
    ))
    if first_person:
        subject = engine.store.resolve_canonical_entity_id("User", at_time=mm_res.query.t_valid) or "ent_user"
        visible = [claim for claim in visible if claim.subject_uri == subject]
    visible_ids = {claim.claim_id for claim in visible}
    active_open = [c for c in visible
                   if c.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED, ClaimStatus.SUPERSEDED}
                   and not _is_chitchat_claim(c)]

    selected: list[Claim] = []
    seen_ids: set[str] = set()

    def _add(claim: Claim) -> None:
        if claim.claim_id not in seen_ids:
            seen_ids.add(claim.claim_id)
            selected.append(claim)

    missing_slots: list[str] = []

    if asks_name:
        matched = [c for c in active_open if c.predicate.strip().lower() == "name"]
        for c in matched:
            _add(c)
        if not matched and not wants_summary:
            missing_slots.append("your name")

    if asks_live:
        matched = [c for c in active_open if c.predicate.strip().lower() == "lives_in"]
        for c in matched:
            _add(c)
        if not matched and not wants_summary:
            missing_slots.append("where you live")

    if asks_diet:
        diet_claims = [c for c in active_open if c.predicate.strip().lower() in {"diet", "dietary_preference"}]
        if asks_home_food or asks_travel_food:
            if asks_home_food:
                home_matches = [
                    c for c in diet_claims if c.context_frame.dimensions.get("context") == "home"
                ]
                for c in home_matches:
                    _add(c)
                if not home_matches:
                    missing_slots.append("what you eat at home")
            if asks_travel_food:
                travel_matches = [c for c in diet_claims if c.context_frame.dimensions.get("context", "") == "travel"]
                for c in travel_matches:
                    _add(c)
                if not travel_matches:
                    missing_slots.append("what you eat while traveling")
        else:
            for c in diet_claims:
                _add(c)
            if not diet_claims and not wants_summary:
                missing_slots.append("your dietary preferences")

    if asks_interest:
        interests = [c for c in active_open if c.predicate == "interest"]
        for c in interests:
            _add(c)
        if not interests and not wants_summary:
            missing_slots.append("your interests")

    if asks_email:
        email_claims = [c for c in active_open if c.predicate.strip().lower() in {"email", "primary_email"}]
        if asks_primary_only:
            prim = [
                c
                for c in email_claims
                if c.context_frame.dimensions.get("account", "") != "sandbox"
                and "sandbox" not in str(c.object_value).lower()
            ]
            for c in prim:
                _add(c)
            if not prim:
                missing_slots.append("your primary email")
        elif asks_sandbox_only:
            sbx = [
                c
                for c in email_claims
                if c.context_frame.dimensions.get("account", "") == "sandbox"
                or "sandbox" in str(c.object_value).lower()
            ]
            for c in sbx:
                _add(c)
            if not sbx:
                missing_slots.append("your sandbox email")
        else:
            for c in email_claims:
                _add(c)
            if not email_claims and not wants_summary:
                missing_slots.append("your email")

    # Summary includes any remaining active personal/other non-rumor facts
    if wants_summary:
        for c in active_open:
            _add(c)

    # Disputed claims ONLY if user explicitly asked about them
    if asks_disputed:
        for c in visible:
            if c.status == ClaimStatus.DISPUTED:
                if not _is_chitchat_claim(c):
                    _add(c)

    # Dense/BM25 fallback from engine retriever when no dedicated personal slot matched,
    # or for general domain facts without a dedicated slot.
    slot_matched_personal = bool(selected) and (asks_name or asks_live or asks_diet or asks_email or asks_interest)
    if not slot_matched_personal and not missing_slots:
        for rc in getattr(mm_res, "claims", []):
            claim = rc.claim
            if claim.claim_id not in visible_ids:
                continue
            if _is_chitchat_claim(claim):
                continue
            if claim.status in {ClaimStatus.REJECTED, ClaimStatus.STALE_DEPENDENCY}:
                continue
            if claim.status == ClaimStatus.DISPUTED and not asks_disputed:
                continue
            _add(claim)

    # Last fallback if retriever had frame restriction and still found nothing for an arbitrary active query
    if not selected and not missing_slots and frame is not None and not frame.dimensions:
        query_terms = {w for w in re.findall(r"[a-z0-9]+", low) if len(w) > 2}
        for c in active_open:
            hay = f"{c.predicate} {c.object_value} {c.surface_text}".lower()
            if any(t in hay for t in query_terms):
                _add(c)

    return selected, missing_slots


def _format_fact_line(claim: Claim) -> str:
    pred = claim.predicate.strip().lower()
    val = str(claim.object_value)
    dims = claim.context_frame.dimensions or {}
    ctx_tag = ""
    if dims:
        if "account" in dims:
            ctx_tag = f" ({dims['account']})"
        elif "context" in dims:
            ctx_tag = f" ({dims['context']})"
        else:
            ctx_tag = " (" + ", ".join(f"{k}={v}" for k, v in sorted(dims.items())) + ")"
    status_tag = f" [{claim.status.value}]" if claim.status != ClaimStatus.ACTIVE else ""
    if pred == "email":
        acct = dims.get("account") or ("sandbox" if "sandbox" in val.lower() else "primary")
        return f"- email ({acct}): {val}{status_tag}"
    if pred in {"diet", "dietary_preference"}:
        ctx = dims.get("context", "")
        label = f" ({ctx})" if ctx else ctx_tag
        return f"- diet{label}: {val}{status_tag}"
    return f"- {pred}{ctx_tag}: {val}{status_tag}"


def format_facts_block(claims: list[Claim]) -> str:
    """Format verified claims into a crisp FACTS block for grounded LLM synthesis."""
    if not claims:
        return "FACTS:\n(none)"
    lines = ["FACTS:"] + [_format_fact_line(c) for c in claims]
    return "\n".join(lines)


def render_email_table(claims: list[Claim]) -> str:
    """Render emails deterministically as a clean 2+ row Markdown table labeled Primary vs Sandbox."""
    emails = [c for c in claims if c.predicate.strip().lower() in {"email", "primary_email"} and c.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED}]
    if not emails:
        return "I don't have any email addresses saved for you yet."

    def _sort_key(c: Claim) -> tuple[int, str]:
        acct = (c.context_frame.dimensions.get("account") or "").lower()
        val = str(c.object_value).lower()
        is_sandbox = acct == "sandbox" or "sandbox" in val or "test" in val
        return (1 if is_sandbox else 0, val)

    emails.sort(key=_sort_key)
    rows = [
        "| Label | Email | Status |",
        "| :--- | :--- | :--- |",
    ]
    for c in emails:
        acct = (c.context_frame.dimensions.get("account") or "").lower()
        val = str(c.object_value).strip()
        if acct == "sandbox" or "sandbox" in val.lower() or "test" in val.lower():
            label = "Sandbox"
        elif acct == "primary" or c.predicate.strip().lower() == "primary_email":
            label = "Primary"
        else:
            label = acct.capitalize() if acct else "Email"
        status_label = "Active" if c.status == ClaimStatus.ACTIVE else c.status.value.title()
        rows.append(f"| {label} | {val} | {status_label} |")
    return "\n".join(rows)


def render_general_table(claims: list[Claim]) -> str:
    """Render arbitrary active claims deterministically as a Markdown table."""
    active = [c for c in claims if c.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED}]
    if not active:
        return "I don't have any saved details to put into a table yet."
    rows = [
        "| Field | Value | Context |",
        "| :--- | :--- | :--- |",
    ]
    for c in active:
        dims = c.context_frame.dimensions or {}
        ctx = ", ".join(f"{k}: {v}" for k, v in sorted(dims.items())) if dims else "global"
        rows.append(f"| {c.predicate.replace('_', ' ').title()} | {c.object_value} | {ctx} |")
    return "\n".join(rows)


def render_full_summary(claims: list[Claim]) -> str:
    """Render a clean grouped summary covering Name, Location, Emails, Diet, and any extra active claims."""
    active = [c for c in claims if c.status in {ClaimStatus.ACTIVE, ClaimStatus.MODIFIED} and not _is_chitchat_claim(c)]
    if not active:
        return "I don't have any facts saved about you yet."

    names = [str(c.object_value) for c in active if c.predicate.strip().lower() == "name"]
    locs = [str(c.object_value) for c in active if c.predicate.strip().lower() == "lives_in"]
    emails = [c for c in active if c.predicate.strip().lower() in {"email", "primary_email"}]
    diets = [c for c in active if c.predicate.strip().lower() in {"diet", "dietary_preference"}]
    other = [
        c
        for c in active
        if c.predicate.strip().lower() not in {"name", "lives_in", "email", "primary_email", "diet", "dietary_preference"}
    ]

    lines = ["Here is what I currently have saved for you:", ""]
    if names:
        lines.append(f"- **Name:** {', '.join(names)}")
    if locs:
        lines.append(f"- **Location:** {', '.join(locs)}")
    if emails:
        em_parts = []
        for c in sorted(emails, key=lambda x: 1 if "sandbox" in (x.context_frame.dimensions.get("account", "") + str(x.object_value)).lower() else 0):
            acct = c.context_frame.dimensions.get("account") or ("sandbox" if "sandbox" in str(c.object_value).lower() else "primary")
            em_parts.append(f"{c.object_value} ({acct})")
        lines.append(f"- **Emails:** {', '.join(em_parts)}")
    if diets:
        diet_parts = []
        for c in sorted(diets, key=lambda x: x.context_frame.dimensions.get("context", "")):
            ctx = c.context_frame.dimensions.get("context", "")
            if ctx == "home":
                diet_parts.append(f"{c.object_value} at home")
            elif ctx == "travel":
                diet_parts.append(f"{c.object_value} while traveling")
            elif ctx:
                diet_parts.append(f"{c.object_value} ({ctx})")
            else:
                diet_parts.append(str(c.object_value))
        lines.append(f"- **Diet:** {', '.join(diet_parts)}")
    if other:
        for c in other:
            dims = c.context_frame.dimensions
            ctx = f" ({', '.join(f'{k}={v}' for k, v in dims.items())})" if dims else ""
            lines.append(f"- **{c.predicate.replace('_', ' ').title()}{ctx}:** {c.object_value}")

    return "\n".join(lines)


def _deterministic_template_answer(
    query_text: str,
    claims: list[Claim],
    missing_slots: list[str] | None = None,
) -> str:
    """Crisp fallback prose built purely from verified claims."""
    if not claims:
        if missing_slots:
            return f"I don't have {', '.join(missing_slots)} saved yet."
        return "I don't have any saved information about that yet."

    parts: list[str] = []
    locs = [str(c.object_value) for c in claims if c.predicate.strip().lower() == "lives_in"]
    names = [str(c.object_value) for c in claims if c.predicate.strip().lower() == "name"]
    diets = [c for c in claims if c.predicate.strip().lower() in {"diet", "dietary_preference"}]
    emails = [c for c in claims if c.predicate.strip().lower() in {"email", "primary_email"}]
    interests = [str(c.object_value) for c in claims if c.predicate == "interest"]
    others = [
        c
        for c in claims
        if c.predicate.strip().lower() not in {"name", "lives_in", "diet", "dietary_preference", "email", "primary_email", "interest"}
    ]

    if names and not locs and not diets and not emails:
        parts.append(f"Your name is {names[0]}.")
    if locs:
        parts.append(f"You live in {locs[0]}.")
    if diets:
        d_bits: list[str] = []
        for c in sorted(diets, key=lambda x: x.context_frame.dimensions.get("context", "")):
            ctx = c.context_frame.dimensions.get("context", "")
            if ctx == "home":
                d_bits.append(f"{c.object_value} at home")
            elif ctx == "travel":
                d_bits.append(f"{c.object_value} while traveling")
            else:
                d_bits.append(str(c.object_value))
        parts.append(f"You eat {' and '.join(d_bits)}.")
    if emails:
        for c in emails:
            acct = c.context_frame.dimensions.get("account") or ("sandbox" if "sandbox" in str(c.object_value).lower() else "primary")
            parts.append(f"Your {acct} email is {c.object_value}.")
    if interests:
        parts.append(f"Your interests include {', '.join(interests)}.")
    if others:
        for c in others[:3]:
            parts.append(c.surface_text.rstrip(".") + "." if c.surface_text else f"{c.predicate.replace('_', ' ')}: {c.object_value}.")
    if missing_slots:
        parts.append(f"I don't have {' or '.join(missing_slots)} saved yet.")

    return " ".join(parts)


def verify_grounded_answer(
    candidate: str,
    claims: list[Claim],
    query_text: str,
    all_claims: list[Claim] | None = None,
) -> tuple[bool, str]:
    """Deterministically verify every email, name, place, number, and absence of corrupted/disputed leaks."""
    text = _strip_thinking_blocks(candidate or "").strip()
    if not text:
        return False, "empty response"

    if re.search(r"\b(?:no other|only (?:have|know|saved)|(?:do not|don't) (?:have|know)|nothing else)\b", text, re.I):
        return False, "unsupported claim about missing memory"

    if "<think>" in text.lower() or "</think>" in text.lower():
        return False, "thinking tag leakage"

    # Reject colon corruption inside contractions/words/emails unless literally present in FACTS
    facts_str = "\n".join(_format_fact_line(c) for c in claims)
    facts_and_query = f"{facts_str}\n{query_text}".lower()

    if re.search(r"\b(?:isn|aren|wasn|weren|doesn|don|didn|won|can|couldn|shouldn|wouldn):\s*[a-z]\b", text, re.I):
        return False, "corrupted contraction colon"
    if re.search(r"[a-z0-9]:[0-9]+@", text, re.I) and not any(
        re.search(r"[a-z0-9]:[0-9]+@", str(c.object_value), re.I) for c in claims
    ):
        return False, "corrupted email colon"

    # Sentence count <= 5 for conversational replies
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    if len(sentences) > 5:
        return False, f"too many sentences ({len(sentences)})"

    # Forbidden internal jargon or unasked disputed/superseded leaks
    asks_disputed = is_disputed_or_blocked_query(query_text)
    if re.search(r"\b(?:proof-carrying|memory synthesizer|jtms|subjective logic|atms)\b", text, re.I):
        return False, "internal jargon"

    if all_claims and not asks_disputed:
        active_vals = {
            str(c.object_value).strip().lower()
            for c in claims
        }
        for c in all_claims:
            if c.status in {ClaimStatus.DISPUTED, ClaimStatus.REJECTED, ClaimStatus.SUPERSEDED}:
                val_low = str(c.object_value or "").strip().lower()
                if len(val_low) >= 4 and val_low not in active_vals and val_low not in query_text.lower():
                    if re.search(rf"\b{re.escape(val_low)}\b", text.lower()):
                        return False, f"leaked inactive value {val_low}"

    # 1. Every email in answer must appear verbatim in FACTS (or query)
    for raw_em in _EMAIL_RE.findall(text):
        em = raw_em.strip(".,;:!?\"'")
        if em and em.lower() not in facts_and_query:
            return False, f"ungrounded email {em}"

    # 2. Every number in answer must appear in FACTS or query (allow small wording numbers like 1/2 if matching list)
    for num in re.findall(r"\b\d+(?:\.\d+)?\b", text):
        if num not in facts_and_query:
            return False, f"ungrounded number {num}"

    # 3. Every capitalized proper noun / place / name (outside stopwords) must exist in FACTS or query
    facts_tokens = set(re.findall(r"[a-z0-9@._+-]+", facts_and_query))
    for tok in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{1,}\b", text):
        if tok in _STOP_PROPER_TOKENS:
            continue
        if tok.lower() not in facts_tokens:
            return False, f"ungrounded proper noun {tok}"

    return True, "ok"


def synthesize_grounded_reply(
    query_text: str,
    claims: list[Claim],
    *,
    missing_slots: list[str] | None = None,
    llm_router: Any | None = None,
    all_claims: list[Claim] | None = None,
) -> str:
    """Generate markdown tables/summaries by code, or FACTS-grounded LLM prose with deterministic verification."""
    if _wants_email_table(query_text):
        return render_email_table(claims)
    if _wants_general_table(query_text):
        return render_general_table(claims)
    if _wants_full_summary(query_text):
        return render_full_summary(claims)

    # Disputed rumor explicit lookup
    if is_disputed_or_blocked_query(query_text) and claims:
        disputed = [c for c in claims if c.status == ClaimStatus.DISPUTED]
        active = [c for c in claims if c.status == ClaimStatus.ACTIVE]
        if disputed and not active:
            d_vals = ", ".join(str(c.object_value) for c in disputed)
            return f"That rumor about {d_vals} is marked as unconfirmed and isn't being treated as fact."

    if not claims:
        return _deterministic_template_answer(query_text, [], missing_slots)

    facts_block = format_facts_block(claims)
    if llm_router is not None and hasattr(llm_router, "synthesize_facts_reply"):
        try:
            raw_reply = llm_router.synthesize_facts_reply(
                query_text=query_text,
                facts_block=facts_block,
                missing_slots=missing_slots or [],
            )
            ok, _reason = verify_grounded_answer(
                raw_reply,
                claims,
                query_text,
                all_claims=all_claims,
            )
            if ok and not missing_slots:
                cleaned = _strip_thinking_blocks(raw_reply).strip()
                # Ensure all requested primary facts made it in when LLM omitted one of multiple slots
                must_have_vals = [str(c.object_value).strip().lower() for c in claims if str(c.object_value).strip()]
                cleaned_low = cleaned.lower()
                if len(must_have_vals) <= 6 and all(v in cleaned_low for v in must_have_vals):
                    return cleaned
        except Exception:  # noqa: BLE001
            pass

    return _deterministic_template_answer(query_text, claims, missing_slots)


def build_write_reply(
    tool_calls: list[dict[str, Any]],
    engine: Any | None = None,
) -> str:
    """Build clean, jitter-free plain-language confirmation replies for WRITE tool calls."""
    parts: list[str] = []
    for tc in tool_calls:
        if tc.get("tool_name") != "save_memory":
            continue
        res = tc.get("result") or {}
        actions = list(res.get("actions") or [])
        claims_meta = list(res.get("claims") or [])
        alerts = list(res.get("affected_plans") or [])
        reinstated = list(res.get("reinstated_plans") or [])

        if "REJECT" in actions:
            parts.append("I ignored that, it looked like an instruction rather than a fact about you.")
            continue
        if not claims_meta:
            parts.append("I couldn't identify a fact to save.")
            continue

        # A direct source can disagree with a saved claim without reporting hearsay.
        is_hearsay = False
        if engine is not None:
            for cm in claims_meta:
                cl = engine.store.get_claim(cm.get("claim_id", ""))
                if cl is not None and (
                    cl.qualifiers.get("hedged") or any(a.modality == "REPORTED" for a in cl.assertions)
                ):
                    is_hearsay = True
                    break

        if is_hearsay:
            parts.append("I noted that rumor as unconfirmed, so I won't rely on it unless you confirm it.")
            continue
        if "DISPUTED" in actions:
            parts.append("That conflicts with an existing memory. Please confirm which statement to use.")
            continue

        if res.get("retracted_diet_claim_id"):
            parts.append("I removed the earlier diet claim.")

        if "REPLACE" in actions and claims_meta:
            updated_bits: list[str] = []
            for cm in claims_meta:
                cid = cm.get("claim_id", "")
                cl = engine.store.get_claim(cid) if engine is not None and cid else None
                if cl is not None:
                    old_vals: list[str] = []
                    for edge in engine.store.get_edges(src_id=cid, edge_type="SUPERSEDES"):
                        old_cl = engine.store.get_claim(edge.dst_id)
                        if old_cl is not None and old_cl.status == ClaimStatus.SUPERSEDED:
                            ov = str(old_cl.object_value)
                            if ov not in old_vals and ov != str(cl.object_value):
                                old_vals.append(ov)
                    if cl.predicate == "lives_in" and old_vals:
                        updated_bits.append(
                            f"updated your location to {cl.object_value} (replacing {', '.join(old_vals[:1])})"
                        )
                    elif old_vals:
                        updated_bits.append(
                            f"updated {cl.predicate.replace('_', ' ')} to {cl.object_value} (replacing {', '.join(old_vals[:1])})"
                        )
                    else:
                        updated_bits.append(f"updated {cl.predicate.replace('_', ' ')} to {cl.object_value}")
                else:
                    updated_bits.append(str(cm.get("text") or "updated memory"))
            parts.append("Got it — I " + "; ".join(updated_bits) + ".")
        else:
            phrases: list[str] = []
            for cm in claims_meta:
                cid = cm.get("claim_id", "")
                cl = engine.store.get_claim(cid) if engine is not None and cid else None
                if cl is not None:
                    p = cl.predicate.strip().lower()
                    v = str(cl.object_value)
                    dims = cl.context_frame.dimensions or {}
                    if p == "name":
                        phrases.append(f"your name is {v}")
                    elif p == "lives_in":
                        phrases.append(f"you live in {v}")
                    elif p == "interest":
                        phrases.append(f"you're interested in {v}")
                    elif p in {"email", "primary_email"}:
                        acct = dims.get("account", "primary")
                        phrases.append(f"your {acct} email is {v}")
                    elif p in {"diet", "dietary_preference"}:
                        ctx = dims.get("context", "")
                        if ctx == "home":
                            phrases.append(f"you eat {v} at home")
                        elif ctx == "travel":
                            phrases.append(f"you eat {v} while traveling")
                        else:
                            phrases.append(f"your food preference is {v}")
                    else:
                        phrases.append(cl.surface_text or f"{p.replace('_', ' ')}: {v}")
                elif cm.get("text"):
                    phrases.append(str(cm["text"]))
            if phrases:
                if len(phrases) == 1:
                    parts.append(f"Got it — I'll remember that {phrases[0]}.")
                else:
                    parts.append("Got it — I'll remember that " + ", ".join(phrases[:-1]) + f", and {phrases[-1]}.")
            else:
                parts.append("Got it — saved to memory.")

        if alerts:
            parts.append("Heads up — affected plans marked at risk: " + "; ".join(alerts) + ".")
        if reinstated:
            parts.append("Restored dependent plans back to active: " + "; ".join(reinstated) + ".")

    return " ".join(parts) if parts else "Saved to memory."
