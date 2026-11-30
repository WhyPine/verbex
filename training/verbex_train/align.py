"""Aligns teacher (LLM) labels to byte spans of the source text.

The teacher must return, for every extractive field, the *verbatim* source text
("surface") and optionally a longer evidence quote that contains it. Labels
that cannot be aligned unambiguously are dropped, never fuzzily matched, so
the model is never trained to point at text that is not there (DESIGN.md §8).
"""

from __future__ import annotations


def _all(hay: bytes, needle: bytes) -> list[int]:
    out, i = [], hay.find(needle)
    while i != -1:
        out.append(i)
        i = hay.find(needle, i + 1)
    return out


def align(text: str, surface: str, evidence: str | None = None, occurrence: int | None = None) -> tuple[int, int] | None:
    """Returns the byte span [start, end) of `surface` in `text`, or None if absent or ambiguous.

    Disambiguation order: a unique `evidence` quote that contains `surface`;
    else an explicit 0-based `occurrence`; else `surface` must occur exactly once.
    """
    t, s = text.encode("utf-8"), surface.strip().encode("utf-8")
    if not s:
        return None
    hits = _all(t, s)
    if not hits:
        return None
    if evidence:
        ev = evidence.encode("utf-8")
        ev_hits = _all(t, ev)
        if len(ev_hits) == 1:
            inner = _all(ev, s)
            if len(inner) == 1:
                start = ev_hits[0] + inner[0]
                return start, start + len(s)
    if occurrence is not None:
        return (hits[occurrence], hits[occurrence] + len(s)) if 0 <= occurrence < len(hits) else None
    if len(hits) == 1:
        return hits[0], hits[0] + len(s)
    return None
