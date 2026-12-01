"""Verbex: deterministic, hallucination-free text-to-JSON extraction.

    >>> from verbex import Extractor
    >>> ex = Extractor("verbex-base.vbx")
    >>> result = ex.extract("Invoice total: $1,234.50", {
    ...     "type": "object",
    ...     "properties": {"total": {"type": "number", "description": "Invoice total"}},
    ... })
    >>> result.data
    {'total': Decimal('1234.5')}

The schema may be a JSON Schema dict, a JSON string, or a Pydantic v2 model
class. Every non-null string/number/date value is copied from the input; its
byte offsets are in ``result.provenance``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal
from os import PathLike
from typing import Any, Union

from . import _verbex

__all__ = ["Extractor", "Result", "Provenance", "ENGINE_VERSION"]

ENGINE_VERSION: str = _verbex.ENGINE_VERSION

SchemaLike = Union[dict, str, type]


@dataclass(frozen=True)
class Provenance:
    path: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Result:
    data: dict
    """Extracted data. Numbers are ``decimal.Decimal`` (exact, as written)."""
    data_json: str
    """Canonical JSON text of ``data`` (sorted keys, exact decimals)."""
    provenance: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    output_hash: str = ""
    run_id: str = ""
    missing_required: list = field(default_factory=list)
    """Paths of schema-``required`` fields that came out null. Empty means complete."""

    @property
    def complete(self) -> bool:
        """True when every ``required`` field was found: safe to pass on without review."""
        return not self.missing_required


def _schema_json(schema: SchemaLike) -> str:
    if isinstance(schema, str):
        return schema
    if isinstance(schema, dict):
        return json.dumps(schema)
    if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
        return json.dumps(schema.model_json_schema())
    raise TypeError("schema must be a dict, a JSON string, or a Pydantic model class")


class Extractor:
    """Loads a ``.vbx`` model once; ``extract`` is thread-safe and releases the GIL."""

    def __init__(self, model: Union[str, PathLike, bytes]):
        if isinstance(model, (bytes, bytearray)):
            self._inner = _verbex.Extractor.from_bytes(bytes(model))
        else:
            self._inner = _verbex.Extractor.from_file(str(model))

    @property
    def model_hash(self) -> str:
        return self._inner.model_hash

    def extract(self, text: str, schema: SchemaLike) -> Result:
        data_json, full = self._inner.extract_json(text, _schema_json(schema))
        raw = json.loads(full, parse_float=Decimal)
        return Result(
            data=raw["data"],
            data_json=data_json,
            provenance=[Provenance(**p) for p in raw["provenance"]],
            warnings=raw["warnings"],
            output_hash=raw["output_hash"],
            run_id=raw["run_id"],
            missing_required=raw.get("missing_required", []),  # absent from engines < 0.3
        )

    def extract_model(self, text: str, model_cls: type) -> Any:
        """Extracts and validates into an instance of a Pydantic model class."""
        return model_cls.model_validate(self.extract(text, model_cls).data)
