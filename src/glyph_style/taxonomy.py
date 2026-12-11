"""Hierarchical CJK script and typeface style taxonomy with adjacency graph and production rules."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path

import yaml


@dataclass(frozen=True)
class StyleEntry:
    id: str
    en: str
    definition: str
    zh: str = ""
    ja: str = ""
    parent: str | None = None
    allowed_production: tuple[str, ...] = ()


@dataclass(frozen=True)
class StyleTaxonomy:
    version: int
    coarse: tuple[StyleEntry, ...]
    fine: tuple[StyleEntry, ...]
    auxiliary: tuple[StyleEntry, ...]
    adjacency: dict[str, frozenset[str]]
    external_mappings: dict[str, dict[str, str]]
    glyph_atlas_mapping: dict[str, str | None]

    @property
    def coarse_ids(self) -> tuple[str, ...]:
        return tuple(entry.id for entry in self.coarse)

    @property
    def fine_ids(self) -> tuple[str, ...]:
        return tuple(entry.id for entry in self.fine)

    @property
    def auxiliary_ids(self) -> tuple[str, ...]:
        return tuple(entry.id for entry in self.auxiliary)

    @property
    def valid_style_ids(self) -> frozenset[str]:
        return frozenset(self.coarse_ids) | frozenset(self.fine_ids)

    @property
    def all_ids(self) -> frozenset[str]:
        return self.valid_style_ids | frozenset(self.auxiliary_ids)

    def to_coarse(self, label: str) -> str:
        """Collapse a fine or coarse style ID to its coarse parent ID."""
        if label in self.coarse_ids:
            return label
        if label in self.fine_ids:
            return label.split("/", 1)[0]
        if label in self.auxiliary_ids:
            return label
        raise ValueError(f"unknown style label: {label!r}")

    def to_glyph_atlas(self, label: str) -> str | None:
        """Map a style ID back to `glyph-atlas/data/vocab/style.yaml`, or None if unmapped."""
        coarse = self.to_coarse(label)
        if coarse in self.auxiliary_ids:
            return coarse if coarse in ("mixed", "unassessed") else None
        return self.glyph_atlas_mapping.get(coarse)

    def is_valid(self, label: str, *, allow_auxiliary: bool = False) -> bool:
        return label in (self.all_ids if allow_auxiliary else self.valid_style_ids)

    def subtypes_of(self, coarse_id: str) -> tuple[StyleEntry, ...]:
        return tuple(entry for entry in self.fine if entry.parent == coarse_id)

    def entry(self, label: str) -> StyleEntry:
        for group in (self.coarse, self.fine, self.auxiliary):
            for item in group:
                if item.id == label:
                    return item
        raise KeyError(f"unknown style label: {label!r}")

    def neighbors(self, label: str) -> frozenset[str]:
        """Return coarse style IDs adjacent to `label`'s coarse parent."""
        coarse = self.to_coarse(label)
        return self.adjacency.get(coarse, frozenset())

    def are_adjacent(self, a: str, b: str) -> bool:
        """Return True if two styles have distinct coarse parents connected in `adjacency`."""
        ca, cb = self.to_coarse(a), self.to_coarse(b)
        return ca != cb and cb in self.adjacency.get(ca, frozenset())

    def is_production_allowed(self, label: str, production: str) -> bool:
        """Check whether `production` is permitted for `label` (empty production always passes)."""
        if not production:
            return True
        coarse = self.to_coarse(label)
        if coarse in self.auxiliary_ids:
            return True
        allowed = self.entry(coarse).allowed_production
        if not allowed:
            return True
        return any(production == prefix or production.startswith(prefix + "/") for prefix in allowed)

    def map_external(self, source: str, raw_label: str) -> str:
        mapping = self.external_mappings.get(source)
        if mapping is None:
            raise KeyError(f"unknown external mapping source: {source!r}")
        if raw_label not in mapping:
            raise KeyError(f"unknown label {raw_label!r} for source {source!r}")
        return mapping[raw_label]


def _parse_taxonomy(raw: dict) -> StyleTaxonomy:
    coarse_list: list[StyleEntry] = []
    fine_list: list[StyleEntry] = []
    seen: set[str] = set()

    for item in raw.get("coarse", []):
        cid = item["id"]
        if "/" in cid:
            raise ValueError(f"coarse style ID must not contain '/': {cid!r}")
        if cid in seen:
            raise ValueError(f"duplicate style ID: {cid!r}")
        seen.add(cid)
        coarse_list.append(
            StyleEntry(
                id=cid,
                en=item["en"],
                zh=item.get("zh", ""),
                ja=item.get("ja", ""),
                definition=item["definition"],
                parent=None,
                allowed_production=tuple(item.get("allowed_production", ())),
            )
        )
        for sub in item.get("subtypes", []):
            sid = sub["id"]
            if not sid.startswith(cid + "/"):
                raise ValueError(f"subtype {sid!r} must start with '{cid}/'")
            if sid in seen:
                raise ValueError(f"duplicate style ID: {sid!r}")
            seen.add(sid)
            fine_list.append(
                StyleEntry(
                    id=sid,
                    en=sub["en"],
                    zh=sub.get("zh", ""),
                    ja=sub.get("ja", ""),
                    definition=sub["definition"],
                    parent=cid,
                )
            )

    aux_list: list[StyleEntry] = []
    for item in raw.get("auxiliary", []):
        aid = item["id"]
        if aid in seen:
            raise ValueError(f"duplicate style ID: {aid!r}")
        seen.add(aid)
        aux_list.append(StyleEntry(id=aid, en=item["en"], definition=item["definition"]))

    coarse_set = {e.id for e in coarse_list}
    adj_sets: dict[str, set[str]] = defaultdict(set)
    for edge in raw.get("adjacency", []):
        a, b = str(edge[0]), str(edge[1])
        if a not in coarse_set or b not in coarse_set:
            raise ValueError(f"adjacency edge references unknown coarse style: {edge!r}")
        adj_sets[a].add(b)
        adj_sets[b].add(a)

    return StyleTaxonomy(
        version=int(raw.get("version", 1)),
        coarse=tuple(coarse_list),
        fine=tuple(fine_list),
        auxiliary=tuple(aux_list),
        adjacency={k: frozenset(v) for k, v in adj_sets.items()},
        external_mappings=dict(raw.get("external_mappings", {})),
        glyph_atlas_mapping=dict(raw.get("glyph_atlas_mapping", {})),
    )


def load_taxonomy(path: Path | None = None) -> StyleTaxonomy:
    """Load and validate a taxonomy YAML file (defaults to the packaged `styles.yaml`)."""
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
    else:
        text = resources.files("glyph_style.data").joinpath("styles.yaml").read_text(encoding="utf-8")
    return _parse_taxonomy(yaml.safe_load(text))


@cache
def default_taxonomy() -> StyleTaxonomy:
    return load_taxonomy()
