"""FalkorDB OpenCypher graph mirror for multi-hop constraints and blast radius."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from memorymesh.config import get_settings
from memorymesh.domain.models import Claim, Entity, Justification

try:
    from falkordb import FalkorDB
except ImportError:  # pragma: no cover - defensive fallback if driver absent
    FalkorDB = None  # type: ignore[assignment]

__all__ = [
    "DEFAULT_CONSTRAINT_EDGE_TYPES",
    "FalkorDBStore",
    "FalkorDBUnavailableError",
]

_SAFE_REL_TYPE_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")

DEFAULT_CONSTRAINT_EDGE_TYPES: tuple[str, ...] = (
    "USES",
    "DEPENDS_ON",
    "DERIVED_FROM",
    "REQUIRES",
    "INCOMPATIBLE_WITH",
    "CONTRADICTS",
    "SUBJECT_OF",
    "OBJECT_IS",
)


class FalkorDBUnavailableError(ConnectionError):
    """Raised when FalkorDB is unreachable or the driver is unavailable."""


def _validate_edge_type(edge_type: str) -> str:
    cleaned = edge_type.strip().upper()
    if not _SAFE_REL_TYPE_RE.match(cleaned):
        raise ValueError(f"Unsafe or invalid Cypher relationship type: {edge_type!r}")
    return cleaned


def _serialize_scalar_props(properties: dict[str, Any] | None) -> dict[str, Any]:
    """Convert arbitrary property dict into FalkorDB-compatible scalar/JSON properties."""
    if not properties:
        return {}
    out: dict[str, Any] = {}
    for key, val in properties.items():
        safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", str(key))
        if not safe_key:
            continue
        if val is None or isinstance(val, (bool, int, float, str)):
            out[safe_key] = val
        elif isinstance(val, datetime):
            out[safe_key] = val.isoformat()
        else:
            out[safe_key] = json.dumps(val, sort_keys=True, default=str)
    return out


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def _extract_node_dict(node: Any) -> dict[str, Any]:
    if isinstance(node, dict):
        return dict(node)
    props = getattr(node, "properties", None)
    labels = getattr(node, "labels", None)
    if props is not None:
        return {
            "labels": list(labels) if labels else [],
            "properties": dict(props),
        }
    return {"value": str(node)}


def _extract_edge_dict(edge: Any) -> dict[str, Any]:
    if isinstance(edge, dict):
        return dict(edge)
    relation = getattr(edge, "relation", None)
    props = getattr(edge, "properties", None)
    if relation is not None or props is not None:
        return {
            "type": relation,
            "properties": dict(props or {}),
            "src_node": getattr(edge, "src_node", None),
            "dest_node": getattr(edge, "dest_node", None),
        }
    return {"value": str(edge)}


def _parse_path_row(path_obj: Any) -> dict[str, Any]:
    """Normalize a FalkorDB Path object or dict row into a JSON-friendly structure."""
    if isinstance(path_obj, dict):
        return path_obj
    nodes_fn = getattr(path_obj, "nodes", None)
    edges_fn = getattr(path_obj, "edges", None)
    if callable(nodes_fn) and callable(edges_fn):
        nodes = [_extract_node_dict(n) for n in nodes_fn()]
        edges = [_extract_edge_dict(e) for e in edges_fn()]
        target_props = nodes[-1].get("properties", {}) if nodes else {}
        return {
            "nodes": nodes,
            "relationships": edges,
            "hops": len(edges),
            "target_id": target_props.get("claim_id") or target_props.get("entity_id"),
        }
    return {"raw": str(path_obj), "nodes": [], "relationships": [], "hops": 0}


def _infer_endpoint_labels(src_id: str, rel_type: str, dst_id: str) -> tuple[tuple[str, str], tuple[str, str]]:
    """Determine Neo4j/FalkorDB node label and ID key for each endpoint."""
    if rel_type in ("MERGED_INTO", "SPLIT_FROM"):
        return ("Entity", "entity_id"), ("Entity", "entity_id")
    if rel_type == "SUBJECT_OF":
        return ("Entity", "entity_id"), ("Claim", "claim_id")
    if rel_type == "OBJECT_IS":
        return ("Claim", "claim_id"), ("Entity", "entity_id")
    src_pair = ("Entity", "entity_id") if src_id.startswith(("ent_", "entity_")) else ("Claim", "claim_id")
    dst_pair = ("Entity", "entity_id") if dst_id.startswith(("ent_", "entity_")) else ("Claim", "claim_id")
    return src_pair, dst_pair


class FalkorDBStore:
    """Lazy, Docker-tolerant OpenCypher graph mirror backed by FalkorDB."""

    def __init__(
        self,
        host: str | None = None,
        port: int | None = None,
        graph_name: str | None = None,
        *,
        client: Any | None = None,
        connect_timeout: float = 1.5,
    ) -> None:
        cfg = get_settings()
        self.host = host or cfg.falkordb_host
        self.port = int(port if port is not None else cfg.falkordb_port)
        self.graph_name = graph_name or cfg.falkordb_graph
        self.connect_timeout = connect_timeout
        self._client = client
        self._graph: Any | None = None

    def _get_graph(self) -> Any:
        if self._graph is not None:
            return self._graph
        if self._client is None:
            if FalkorDB is None:
                raise FalkorDBUnavailableError("falkordb Python driver is not installed")
            try:
                self._client = FalkorDB(
                    host=self.host,
                    port=self.port,
                    socket_connect_timeout=self.connect_timeout,
                    socket_timeout=self.connect_timeout,
                )
            except Exception as exc:  # noqa: BLE001
                raise FalkorDBUnavailableError(
                    f"Cannot initialize FalkorDB client ({self.host}:{self.port}): {exc}"
                ) from exc
        self._graph = self._client.select_graph(self.graph_name)
        return self._graph

    def _execute(self, cypher: str, params: dict[str, Any] | None = None) -> Any:
        try:
            graph = self._get_graph()
            return graph.query(cypher, params or {})
        except FalkorDBUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001
            # Translate socket/connection failures cleanly without hiding Cypher syntax errors if local.
            msg = str(exc).lower()
            if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or any(
                token in msg for token in ("connection", "refused", "timed out", "socket", "unavailable")
            ):
                raise FalkorDBUnavailableError(
                    f"FalkorDB unreachable at {self.host}:{self.port}: {exc}"
                ) from exc
            raise

    def is_available(self) -> bool:
        """Return True iff FalkorDB responds cleanly to a lightweight RETURN 1 probe."""
        try:
            self._execute("RETURN 1")
        except Exception:  # noqa: BLE001
            return False
        return True

    def project_entity(self, entity: Entity) -> None:
        """MERGE an :Entity node plus optional :MERGED_INTO and :SPLIT_FROM lineage edges."""
        self._execute(
            """
            MERGE (e:Entity {entity_id: $entity_id})
            SET e.uri = $uri,
                e.canonical_name = $canonical_name,
                e.entity_type = $entity_type,
                e.status = $status
            """,
            {
                "entity_id": entity.entity_id,
                "uri": entity.uri,
                "canonical_name": entity.canonical_name,
                "entity_type": entity.entity_type,
                "status": entity.status,
            },
        )
        if entity.merged_into:
            self._execute(
                """
                MATCH (e:Entity {entity_id: $src_id})
                MERGE (t:Entity {entity_id: $dst_id})
                MERGE (e)-[:MERGED_INTO]->(t)
                """,
                {"src_id": entity.entity_id, "dst_id": entity.merged_into},
            )
        if entity.split_from:
            self._execute(
                """
                MATCH (e:Entity {entity_id: $src_id})
                MERGE (s:Entity {entity_id: $dst_id})
                MERGE (e)-[:SPLIT_FROM]->(s)
                """,
                {"src_id": entity.entity_id, "dst_id": entity.split_from},
            )

    def project_claim(self, claim: Claim) -> None:
        """MERGE a reified :Claim node, :ContextFrame, and :Entity subject/object edges."""
        ctx_hash = claim.context_frame.context_hash
        self._execute(
            """
            MERGE (c:Claim {claim_id: $claim_id})
            SET c.rev = $rev,
                c.slot_key = $slot_key,
                c.subject_uri = $subject_uri,
                c.predicate = $predicate,
                c.object_value_json = $object_value_json,
                c.surface_text = $surface_text,
                c.context_hash = $context_hash,
                c.status = $status,
                c.jtms_label = $jtms_label,
                c.b = $b,
                c.d = $d,
                c.u = $u,
                c.a = $a,
                c.t_valid_start = $t_valid_start,
                c.t_valid_end = $t_valid_end,
                c.t_tx_start = $t_tx_start,
                c.t_tx_end = $t_tx_end,
                c.authority_tier = $authority_tier,
                c.primary_source_id = $primary_source_id
            MERGE (f:ContextFrame {context_hash: $context_hash})
            SET f.dimensions_json = $dimensions_json
            MERGE (c)-[:SCOPED_TO]->(f)
            MERGE (subj:Entity {entity_id: $subject_uri})
            ON CREATE SET subj.uri = $subject_uri, subj.canonical_name = $subject_uri
            MERGE (subj)-[:SUBJECT_OF]->(c)
            """,
            {
                "claim_id": claim.claim_id,
                "rev": claim.rev,
                "slot_key": claim.slot_key,
                "subject_uri": claim.subject_uri,
                "predicate": claim.predicate,
                "object_value_json": json.dumps(claim.object_value, default=str),
                "surface_text": claim.surface_text,
                "context_hash": ctx_hash,
                "dimensions_json": json.dumps(claim.context_frame.dimensions, sort_keys=True),
                "status": claim.status.value,
                "jtms_label": claim.jtms_label,
                "b": claim.opinion.b,
                "d": claim.opinion.d,
                "u": claim.opinion.u,
                "a": claim.opinion.a,
                "t_valid_start": _iso(claim.t_valid_start),
                "t_valid_end": _iso(claim.t_valid_end),
                "t_tx_start": _iso(claim.t_tx_start),
                "t_tx_end": _iso(claim.t_tx_end),
                "authority_tier": claim.authority_tier.value,
                "primary_source_id": claim.primary_source_id,
            },
        )
        if claim.object_entity_id:
            self._execute(
                """
                MATCH (c:Claim {claim_id: $claim_id})
                MERGE (obj:Entity {entity_id: $object_entity_id})
                ON CREATE SET obj.uri = $object_entity_id, obj.canonical_name = $object_entity_id
                MERGE (c)-[:OBJECT_IS]->(obj)
                """,
                {"claim_id": claim.claim_id, "object_entity_id": claim.object_entity_id},
            )

    def project_justification(self, justification: Justification) -> None:
        """MERGE a :Justification hypernode and its :SUPPORTS / :REQUIRES_IN / :REQUIRES_OUT edges."""
        self._execute(
            """
            MERGE (j:Justification {just_id: $just_id})
            SET j.target_claim_id = $target_claim_id,
                j.rule_type = $rule_type,
                j.propagation_weight = $propagation_weight,
                j.is_grounded = $is_grounded
            MERGE (t:Claim {claim_id: $target_claim_id})
            MERGE (j)-[:SUPPORTS]->(t)
            """,
            {
                "just_id": justification.just_id,
                "target_claim_id": justification.target_claim_id,
                "rule_type": justification.rule_type,
                "propagation_weight": justification.propagation_weight,
                "is_grounded": justification.is_grounded,
            },
        )
        for in_id in justification.in_claims:
            self._execute(
                """
                MATCH (j:Justification {just_id: $just_id})
                MATCH (t:Claim {claim_id: $target_claim_id})
                MERGE (s:Claim {claim_id: $src_id})
                MERGE (j)-[:REQUIRES_IN]->(s)
                MERGE (t)-[:DEPENDS_ON {polarity: 'IN'}]->(s)
                """,
                {
                    "just_id": justification.just_id,
                    "target_claim_id": justification.target_claim_id,
                    "src_id": in_id,
                },
            )
        for out_id in justification.out_claims:
            self._execute(
                """
                MATCH (j:Justification {just_id: $just_id})
                MATCH (t:Claim {claim_id: $target_claim_id})
                MERGE (s:Claim {claim_id: $src_id})
                MERGE (j)-[:REQUIRES_OUT]->(s)
                MERGE (t)-[:DEPENDS_ON {polarity: 'OUT'}]->(s)
                """,
                {
                    "just_id": justification.just_id,
                    "target_claim_id": justification.target_claim_id,
                    "src_id": out_id,
                },
            )

    def project_edge(
        self,
        src_id: str,
        edge_type: str,
        dst_id: str,
        properties: dict[str, Any] | None = None,
    ) -> None:
        """MERGE a typed epistemic relationship between claim or entity nodes."""
        rel_type = _validate_edge_type(edge_type)
        scalar_props = _serialize_scalar_props(properties)
        (src_label, src_key), (dst_label, dst_key) = _infer_endpoint_labels(src_id, rel_type, dst_id)

        set_clause = ""
        params: dict[str, Any] = {"src_id": src_id, "dst_id": dst_id}
        if scalar_props:
            assignments = [f"r.{k} = $prop_{k}" for k in scalar_props]
            set_clause = "SET " + ", ".join(assignments)
            for k, v in scalar_props.items():
                params[f"prop_{k}"] = v

        cypher = (
            f"MERGE (a:{src_label} {{{src_key}: $src_id}}) "
            f"MERGE (b:{dst_label} {{{dst_key}: $dst_id}}) "
            f"MERGE (a)-[r:{rel_type}]->(b) "
            f"{set_clause}"
        )
        self._execute(cypher, params)

    def apply_outbox_event(
        self,
        event_type: str,
        aggregate_id: str,
        payload: dict[str, Any],
    ) -> None:
        """Dispatch a PostgreSQL graph_outbox event into the corresponding FalkorDB MERGE."""
        del aggregate_id
        handlers = {
            "UPSERT_CLAIM": lambda data: self.project_claim(Claim.model_validate(data)),
            "UPSERT_ENTITY": lambda data: self.project_entity(Entity.model_validate(data)),
            "ADD_JUSTIFICATION": lambda data: self.project_justification(
                Justification.model_validate(data)
            ),
            "ADD_EDGE": lambda data: self.project_edge(
                data["src_id"],
                data["edge_type"],
                data["dst_id"],
                data.get("properties"),
            ),
        }
        handler = handlers.get(event_type)
        if handler is None:
            raise ValueError(f"Unsupported graph_outbox event_type: {event_type}")
        handler(payload)

    def find_multihop_paths(
        self,
        seed_id: str,
        *,
        max_hops: int = 3,
        edge_types: Sequence[str] | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Discover bounded 1..N hop compatibility or dependency paths from a seed node."""
        bounded_hops = max(1, min(int(max_hops), 4))
        rel_list = [_validate_edge_type(t) for t in (edge_types or DEFAULT_CONSTRAINT_EDGE_TYPES)]
        rel_union = "|".join(rel_list)
        cypher = (
            f"MATCH p = (start)-[r:{rel_union}*1..{bounded_hops}]-(target) "
            "WHERE (start.claim_id = $seed_id OR start.entity_id = $seed_id) "
            "AND start <> target "
            "RETURN p "
            "LIMIT $limit"
        )
        try:
            res = self._execute(cypher, {"seed_id": seed_id, "limit": int(limit)})
        except FalkorDBUnavailableError:
            return []

        rows = getattr(res, "result_set", None) or []
        return [_parse_path_row(row[0]) for row in rows if row]

    def get_blast_radius(
        self,
        claim_id: str,
        *,
        max_depth: int = 8,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Return downstream dependent claim IDs and minimum hop depths up to max_depth."""
        bounded_depth = max(1, min(int(max_depth), 16))
        cypher = (
            f"MATCH p = (seed:Claim {{claim_id: $claim_id}})<-[:DEPENDS_ON|DERIVED_FROM*1..{bounded_depth}]-(dep:Claim) "
            "WHERE dep.claim_id <> $claim_id "
            "RETURN dep.claim_id AS claim_id, min(length(p)) AS min_hops "
            "ORDER BY min_hops ASC, claim_id ASC "
            "LIMIT $limit"
        )
        try:
            res = self._execute(cypher, {"claim_id": claim_id, "limit": int(limit)})
        except FalkorDBUnavailableError:
            return []

        rows = getattr(res, "result_set", None) or []
        return [
            {"claim_id": str(row[0]), "depth": int(row[1])}
            for row in rows
            if row and row[0] is not None
        ]

    def export_view_subgraph(self, visible_claim_ids: Sequence[str]) -> dict[str, Any]:
        """Export the subgraph induced by visible_claim_ids for trust-weighted PPR."""
        claim_ids = list(dict.fromkeys(visible_claim_ids))
        if not claim_ids:
            return {"nodes": [], "edges": []}

        cypher = (
            "MATCH (c:Claim)-[r]-(n) "
            "WHERE c.claim_id IN $claim_ids "
            "AND (n:Entity OR (n:Claim AND n.claim_id IN $claim_ids)) "
            "RETURN c.claim_id AS src_claim, type(r) AS rel_type, "
            "COALESCE(n.claim_id, n.entity_id) AS dst_id"
        )
        try:
            res = self._execute(cypher, {"claim_ids": claim_ids})
        except FalkorDBUnavailableError:
            return {"nodes": list(claim_ids), "edges": []}

        rows = getattr(res, "result_set", None) or []
        nodes: set[str] = set(claim_ids)
        edges: list[dict[str, Any]] = []
        for row in rows:
            if len(row) < 3 or row[2] is None:
                continue
            src_id, rel_type, dst_id = str(row[0]), str(row[1]), str(row[2])
            nodes.add(src_id)
            nodes.add(dst_id)
            edges.append({"src_id": src_id, "edge_type": rel_type, "dst_id": dst_id})
        return {"nodes": sorted(nodes), "edges": edges}
