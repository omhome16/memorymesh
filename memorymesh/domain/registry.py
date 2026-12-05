"""Declarative and dynamic provisional predicate registry for MemoryMesh."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from memorymesh.domain.models import Cardinality, ValueType

__all__ = [
    "Cardinality",
    "ConstraintRule",
    "HornRule",
    "PredicateRegistry",
    "PredicateSpec",
    "ValueType",
]


def _normalize_predicate_name(name: str) -> str:
    """Normalize predicate identifiers to canonical lowercase snake_case keys."""
    normalized = "_".join(name.strip().lower().split())
    if not normalized:
        raise ValueError("Predicate name must not be empty")
    return normalized


class PredicateSpec(BaseModel):
    """Typed specification for a known or dynamically registered predicate."""

    name: str
    description: str = ""
    value_type: ValueType = ValueType.STRING
    cardinality: Cardinality = Cardinality.UNKNOWN
    exclusive_with: list[str] = Field(default_factory=list)
    unit_family: str | None = None
    canonical_unit: str | None = None
    enum_values: list[str] = Field(default_factory=list)
    default_half_life_days: float | None = Field(default=None, gt=0.0)
    allow_partial_modify: bool = False
    provisional: bool = False

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        return _normalize_predicate_name(value)

    @field_validator("exclusive_with")
    @classmethod
    def _clean_exclusives(cls, values: list[str]) -> list[str]:
        return [_normalize_predicate_name(item) for item in values if item.strip()]


class ConstraintRule(BaseModel):
    """Declarative cross-predicate denial or compatibility constraint."""

    name: str
    description: str = ""
    kind: str = "denial"
    predicates: list[str] = Field(default_factory=list)
    condition: dict[str, Any] = Field(default_factory=dict)
    severity: str = "ERROR"
    message_template: str = ""


class HornRule(BaseModel):
    """Declarative Horn inference rule for multi-hop dependency and conflict discovery."""

    name: str
    description: str = ""
    head_predicate: str
    body_predicates: list[str] = Field(default_factory=list)
    transitive: bool = False
    max_hops: int = Field(default=4, ge=1, le=16)
    propagation_weight: float = Field(default=1.0, ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("head_predicate")
    @classmethod
    def _clean_head(cls, value: str) -> str:
        return _normalize_predicate_name(value)

    @field_validator("body_predicates")
    @classmethod
    def _clean_body(cls, values: list[str]) -> list[str]:
        return [_normalize_predicate_name(item) for item in values if item.strip()]


def _parse_section_items(raw_section: Any, model_cls: type[BaseModel]) -> list[Any]:
    """Parse a YAML mapping or list section into validated Pydantic model instances."""
    if not raw_section:
        return []
    if isinstance(raw_section, dict):
        items = []
        for key, body in raw_section.items():
            payload = dict(body or {})
            payload.setdefault("name", key)
            items.append(model_cls.model_validate(payload))
        return items
    if isinstance(raw_section, list):
        return [model_cls.model_validate(entry) for entry in raw_section]
    raise TypeError(f"Expected dict or list for {model_cls.__name__} section, got {type(raw_section)}")


class PredicateRegistry:
    """Registry storing declarative YAML predicates, rules, and safe provisional predicates."""

    def __init__(
        self,
        predicates: list[PredicateSpec] | dict[str, PredicateSpec] | None = None,
        constraints: list[ConstraintRule] | None = None,
        rules: list[HornRule] | None = None,
    ) -> None:
        self._predicates: dict[str, PredicateSpec] = {}
        if isinstance(predicates, dict):
            for spec in predicates.values():
                self.register(spec)
        elif predicates:
            for spec in predicates:
                self.register(spec)

        self._constraints: list[ConstraintRule] = list(constraints or [])
        self._rules: list[HornRule] = list(rules or [])

    @classmethod
    def from_yaml(cls, path: str | Path) -> PredicateRegistry:
        """Load predicates, denial constraints, and Horn rules from a YAML pack."""
        resolved = Path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"Predicate pack not found: {resolved}")
        raw_text = resolved.read_text(encoding="utf-8")
        data = yaml.safe_load(raw_text) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Predicate YAML root must be a mapping: {resolved}")

        predicates = _parse_section_items(data.get("predicates"), PredicateSpec)
        constraints = _parse_section_items(data.get("constraints"), ConstraintRule)
        rules = _parse_section_items(data.get("rules"), HornRule)
        return cls(predicates=predicates, constraints=constraints, rules=rules)

    def register(self, spec: PredicateSpec) -> PredicateSpec:
        """Register or update a predicate specification by canonical name."""
        key = _normalize_predicate_name(spec.name)
        self._predicates[key] = spec
        return spec

    def get(self, name: str) -> PredicateSpec | None:
        """Return registered PredicateSpec for name, or None when unseen."""
        key = _normalize_predicate_name(name)
        return self._predicates.get(key)

    def get_or_register_provisional(
        self,
        name: str,
        value_type: ValueType = ValueType.STRING,
    ) -> PredicateSpec:
        """Return existing spec or safely auto-register an unseen provisional predicate."""
        key = _normalize_predicate_name(name)
        existing = self._predicates.get(key)
        if existing is not None:
            return existing

        provisional_spec = PredicateSpec(
            name=key,
            description="Dynamically registered provisional predicate",
            value_type=value_type,
            cardinality=Cardinality.UNKNOWN,
            provisional=True,
        )
        self._predicates[key] = provisional_spec
        return provisional_spec

    def all_predicates(self) -> list[PredicateSpec]:
        """Return all registered predicate specs sorted deterministically by name."""
        return [self._predicates[key] for key in sorted(self._predicates)]

    def is_functional(self, name: str) -> bool:
        """Return True only when the predicate is explicitly registered as ONE cardinality."""
        spec = self.get(name)
        return spec is not None and spec.cardinality == Cardinality.ONE

    def exclusive_predicates(self, name: str) -> set[str]:
        """Return all predicate names declared mutually exclusive with the given predicate."""
        key = _normalize_predicate_name(name)
        spec = self._predicates.get(key)
        related = set(spec.exclusive_with) if spec is not None else set()
        for other_key, other_spec in self._predicates.items():
            if key in other_spec.exclusive_with:
                related.add(other_key)
        return related

    @property
    def constraints(self) -> list[ConstraintRule]:
        """Return registered cross-predicate denial and compatibility constraints."""
        return list(self._constraints)

    @property
    def rules(self) -> list[HornRule]:
        """Return registered declarative Horn inference rules."""
        return list(self._rules)

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __len__(self) -> int:
        return len(self._predicates)
