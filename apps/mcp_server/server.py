"""FastMCP server exposing MemoryMesh epistemic ingestion, recall, audit, and blast-radius tools."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:  # mcp >= 2.0 renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP  # type: ignore[no-redef]

from memorymesh.domain.models import (
    AuthorityTier,
    ContextFrame,
    Episode,
    QueryMode,
    QuerySpec,
)
from memorymesh.domain.registry import PredicateRegistry
from memorymesh.engine import MemoryMeshEngine
from memorymesh.providers.local_ml import LocalMLProvider
from memorymesh.storage.memory_store import InMemoryStore

__all__ = ["create_mcp_server", "mcp"]


def _parse_dt(value: str | None) -> datetime | None:
    if not value or not value.strip():
        return None
    dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00").replace("z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _default_registry() -> PredicateRegistry:
    candidates = [
        Path("predicates/default_companion.yaml"),
        Path(__file__).resolve().parents[2] / "predicates" / "default_companion.yaml",
    ]
    for path in candidates:
        if path.exists():
            return PredicateRegistry.from_yaml(path)
    return PredicateRegistry()


def _default_engine() -> MemoryMeshEngine:
    return MemoryMeshEngine(
        store=InMemoryStore(),
        registry=_default_registry(),
        local_ml=LocalMLProvider(use_fallback=True),
    )


def create_mcp_server(engine: MemoryMeshEngine | None = None) -> FastMCP:
    """Create and configure the MemoryMesh FastMCP server with all 6 epistemic tools."""
    active_engine = engine if engine is not None else _default_engine()
    server = FastMCP("memorymesh")

    @server.tool()
    def remember_observation(
        payload: str,
        source_id: str = "mcp_agent",
        authority_tier: str = "T2_OWNER_OR_EXEC",
        t_ref: str | None = None,
        context_frame: dict[str, str] | None = None,
        structured_hints: list[dict[str, Any]] | dict[str, Any] | None = None,
        root_origin_id: str | None = None,
        channel_auth: str = "verified",
    ) -> dict[str, Any]:
        """Ingest an observation through the 5-stage epistemic pipeline and return decisions & alerts."""
        parsed_tref = _parse_dt(t_ref) or datetime.now(timezone.utc)
        ep = Episode(
            payload=payload,
            source_id=source_id,
            root_origin_id=root_origin_id or source_id,
            authority_tier=AuthorityTier(authority_tier),
            t_ref=parsed_tref,
            channel_auth=channel_auth,
            context_frame=ContextFrame(dimensions=context_frame) if context_frame else None,
            structured_hints=structured_hints,
        )
        res = active_engine.ingest_episode(ep)
        return res.model_dump(mode="json")

    @server.tool()
    def recall_verified_beliefs(
        query_text: str,
        mode: str = "PRESENT",
        frame: dict[str, str] | None = None,
        entities: list[str] | None = None,
        predicate_hints: list[str] | None = None,
        top_k: int = 10,
        include_disputed: bool = True,
    ) -> dict[str, Any]:
        """Retrieve zero-leakage view-gated beliefs with ProofCertificates and epistemic debt."""
        spec = QuerySpec(
            query_text=query_text,
            mode=QueryMode(mode.upper()),
            frame=ContextFrame(dimensions=frame or {}),
            entities=list(entities or []),
            predicate_hints=list(predicate_hints or []),
            top_k=top_k,
            include_disputed=include_disputed,
        )
        res = active_engine.query(spec)
        return res.model_dump(mode="json")

    @server.tool()
    def inspect_memory_provenance(claim_id: str) -> dict[str, Any]:
        """Inspect claim assertions, slot history, decisions, justifications, and audit chain hashes."""
        claim = active_engine.store.get_claim(claim_id)
        if claim is None:
            return {"error": f"Unknown claim_id: {claim_id}"}

        revisions = active_engine.store.get_slot_claims(claim.slot_key, include_superseded=True)
        rev_ids = {c.claim_id for c in revisions} | {claim.claim_id}
        decisions = [
            d.model_dump(mode="json")
            for d in active_engine.store.all_decisions()
            if d.incoming_claim_id in rev_ids
            or any(cid in rev_ids for cid in d.target_claim_ids)
        ]
        audits = [
            a.model_dump(mode="json")
            for a in active_engine.store.all_audit_entries()
            if a.claim_id in rev_ids
        ]
        justs = [j.model_dump(mode="json") for j in active_engine.store.get_justifications_for(claim_id)]
        edges = [e.model_dump(mode="json") for e in active_engine.store.get_edges(node_id=claim_id)]
        ledger_valid, bad_idx = active_engine.verify_audit_chain()
        return {
            "claim": claim.model_dump(mode="json"),
            "slot_revisions": [c.model_dump(mode="json") for c in revisions],
            "decisions": decisions,
            "justifications": justs,
            "edges": edges,
            "audit_entries": audits,
            "ledger_valid": ledger_valid,
            "first_invalid_index": bad_idx,
        }

    @server.tool()
    def query_historical_memory(
        query_text: str,
        t_valid: str | None = None,
        t_tx: str | None = None,
        t_tx_compare: str | None = None,
        mode: str = "AS_OF",
        frame: dict[str, str] | None = None,
        entities: list[str] | None = None,
        predicate_hints: list[str] | None = None,
        top_k: int = 10,
    ) -> dict[str, Any]:
        """Execute 2D bi-temporal AS_OF, AUDIT, or DIFF queries across world time and system time."""
        spec = QuerySpec(
            query_text=query_text,
            mode=QueryMode(mode.upper()),
            frame=ContextFrame(dimensions=frame or {}),
            t_valid=_parse_dt(t_valid),
            t_tx=_parse_dt(t_tx),
            t_tx_compare=_parse_dt(t_tx_compare),
            entities=list(entities or []),
            predicate_hints=list(predicate_hints or []),
            top_k=top_k,
        )
        res = active_engine.query(spec)
        return res.model_dump(mode="json")

    @server.tool()
    def simulate_belief_change(claim_ids: list[str]) -> dict[str, Any]:
        """Run a non-mutating shadow JTMS simulation for retracting or superseding claim_ids."""
        sim = active_engine.simulate_change(claim_ids)
        summaries: dict[str, Any] = {}
        for cid in sim.get("impacted_ids", []):
            c = active_engine.store.get_claim(cid)
            if c is not None:
                summaries[cid] = {
                    "subject_uri": c.subject_uri,
                    "predicate": c.predicate,
                    "object_value": c.object_value,
                    "status": c.status.value,
                    "surface_text": c.surface_text,
                }
        sim["impacted_claims"] = summaries
        sim["state_hash"] = active_engine.get_state_hash()
        return sim

    @server.tool()
    def inspect_dependency_impact(claim_id: str) -> dict[str, Any]:
        """Inspect downstream JTMS dependencies and counterfactual blast radius for claim_id."""
        claim = active_engine.store.get_claim(claim_id)
        if claim is None:
            return {"error": f"Unknown claim_id: {claim_id}"}
        blast = active_engine.blast_radius(claim_id)
        edges = [e.model_dump(mode="json") for e in active_engine.store.get_edges(node_id=claim_id)]
        justs = [
            j.model_dump(mode="json")
            for j in active_engine.store.all_justifications()
            if claim_id == j.target_claim_id or claim_id in j.in_claims or claim_id in j.out_claims
        ]
        return {
            "claim_id": claim_id,
            "impacted_ids": blast.get("impacted_ids", []),
            "transitions": blast.get("transitions", {}),
            "delta_prob": blast.get("delta_prob", {}),
            "justification_paths": blast.get("justification_paths", {}),
            "edges": edges,
            "justifications": justs,
        }

    return server


mcp = create_mcp_server()

if __name__ == "__main__":
    mcp.run()
