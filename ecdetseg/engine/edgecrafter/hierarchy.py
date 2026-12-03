"""Helpers for coarse/fine hierarchical detection (e.g. 鸟/兽/人 + species)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Default coarse-class order when the abstract layer is 鸟 / 兽 / 人.
DEFAULT_GROUP_ORDER = ("鸟", "兽", "人")
# Default leaf list used only when *building* the bundled wildlife group map.
# Inference must read leaf classes from the hierarchy/config, not from this constant.
DEFAULT_LEAF_CLASSES = ("人",)


def resolve_coarse_names(names: Sequence[str], explicit_order: Optional[Sequence[str]] = None) -> List[str]:
    """Stable coarse-class order: explicit, else 鸟/兽/人 if applicable, else sorted."""
    name_set = {str(n) for n in names}
    if explicit_order:
        ordered = [str(n) for n in explicit_order if str(n) in name_set]
    elif name_set <= set(DEFAULT_GROUP_ORDER):
        ordered = [n for n in DEFAULT_GROUP_ORDER if n in name_set]
    else:
        return sorted(name_set)
    leftover = sorted(name_set - set(ordered))
    return ordered + leftover


def normalize_leaf_classes(
    leaf_classes: Optional[Sequence[str]],
    families: Optional[Sequence[str]] = None,
) -> List[str]:
    """Deduplicate leaf names, optionally keeping only those present in ``families``."""
    seen = set()
    out: List[str] = []
    family_set = set(families) if families is not None else None
    for name in leaf_classes or ():
        name = str(name)
        if not name or name in seen:
            continue
        if family_set is not None and name not in family_set:
            continue
        seen.add(name)
        out.append(name)
    return out


FALLBACK_SPECIES_KEYS = ("fallback_species", "unknown_species")


def extract_fallback_species(obj: Any) -> List[str]:
    """Read ``fallback_species`` or ``unknown_species`` from a map, hierarchy, or yaml dict."""
    if not isinstance(obj, dict):
        return []
    for key in FALLBACK_SPECIES_KEYS:
        if key in obj and obj[key] is not None:
            return normalize_leaf_classes(obj[key])
    return []


def format_hierarchical_caption(
    coarse_name: Optional[str],
    coarse_score: Optional[float],
    species_name: Optional[str],
    species_score: Optional[float],
    leaf_classes: Optional[Sequence[str]] = None,
    fallback_species: Optional[Sequence[str]] = None,
    known_species_thresh: Optional[float] = None,
    species_agrees_with_coarse: bool = True,
) -> str:
    """Visualization text for a hierarchical detection.

    If the predicted species is listed in ``fallback_species`` (e.g. 其他),
    return only ``抽象类 分数`` (typically ``兽 0.91``), never the fallback name.
    If the coarse class is listed in ``leaf_classes`` (e.g. 人), return only
    ``抽象类 分数``. If ``known_species_thresh`` is set and the known-species
    score is below it, or the species does not agree with the predicted coarse
    class, return only the coarse caption. Otherwise return
    ``抽象类 分数 / 物种 分数``.
    """
    def _fmt(score: Optional[float]) -> str:
        return f"{score:.2f}" if score is not None else "-"

    def _coarse_only() -> str:
        score = coarse_score if coarse_score is not None else species_score
        name = coarse_name or ""
        return f"{name} {_fmt(score)}".strip()

    leaves = set(leaf_classes or ())
    fallbacks = set(fallback_species or ())
    if species_name in fallbacks:
        return _coarse_only()
    if coarse_name in leaves:
        return _coarse_only()
    if not species_agrees_with_coarse:
        return _coarse_only()
    if known_species_thresh is not None:
        if species_score is None or float(species_score) < float(known_species_thresh):
            return _coarse_only()
    coarse = coarse_name or ""
    species = species_name or ""
    return f"{coarse} {_fmt(coarse_score)} / {species} {_fmt(species_score)}"


def species_agrees_with_family_name(
    species_name: Optional[str],
    family_name: Optional[str],
    species_to_family_name: Optional[Dict[str, str]] = None,
) -> bool:
    """Return whether a displayed species belongs to the predicted coarse name."""
    if not species_to_family_name or not species_name or not family_name:
        return True
    expected = species_to_family_name.get(str(species_name))
    if expected is None:
        return True
    return expected == str(family_name)


def split_name_map(obj: Any) -> Tuple[Dict[str, str], Optional[List[str]]]:
    """Accept a plain species→coarse dict or a structured map with leaf_classes."""
    if not isinstance(obj, dict) or not obj:
        raise ValueError("name map must be a non-empty JSON object")
    for map_key in ("map", "species_to_group", "groups", "species_to_coarse"):
        if map_key in obj and isinstance(obj[map_key], dict):
            leaves = obj.get("leaf_classes")
            if leaves is None:
                return dict(obj[map_key]), None
            return dict(obj[map_key]), [str(x) for x in leaves]
    if "species" in obj and "families" in obj:
        raise ValueError("this looks like a prepared hierarchy.json, not a name map")
    if all(v is None or isinstance(v, str) for v in obj.values()):
        return dict(obj), None
    raise ValueError("Unsupported name-map format")


def _read_json(path: Union[str, Path]) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Hierarchy:
    """Maps a fine species label to a coarse abstract label (group or family).

    The JSON field is still called ``families`` for compatibility; values may be
    科 names or abstract groups such as 鸟 / 兽 / 人.

    ``leaf_classes`` lists coarse names that are leaves at inference time: the
    visualizer shows only the abstract class (no species line). This list is
    data-driven — currently ``["人"]``, but 鸟 can be added later by editing
    the map and regenerating hierarchy.json.

    ``fallback_species`` (alias ``unknown_species``) lists fine species that
    should be visualized as their coarse class only. The current map uses
    ``["其他"]`` mapped to 兽, so inference shows ``兽 分数``, not
    ``兽 / 其他`` and not the word 其他.

    Supported files:
    - Simple map: ``{"黄鼬 Mustela sibirica": "兽", "人": "人", ...}``
    - Structured map: ``{"leaf_classes": ["人"], "fallback_species": ["其他"], "map": {...}}``
    - Prepared hierarchy.json produced by ``tools/prepare_family_hierarchy.py``
    """

    def __init__(
        self,
        families: Sequence[str],
        species: Sequence[str],
        species_to_family: Sequence[int],
        category_id_to_species: Optional[Dict[int, int]] = None,
        species_name_to_id: Optional[Dict[str, int]] = None,
        source: Optional[str] = None,
        leaf_classes: Optional[Sequence[str]] = None,
        fallback_species: Optional[Sequence[str]] = None,
    ) -> None:
        self.families = list(families)
        self.species = list(species)
        if len(species_to_family) != len(self.species):
            raise ValueError("species_to_family must have one entry per species")
        self.species_to_family = [int(x) for x in species_to_family]
        self.category_id_to_species = {int(k): int(v) for k, v in (category_id_to_species or {}).items()}
        self.species_name_to_id = {str(k): int(v) for k, v in (species_name_to_id or {n: i for i, n in enumerate(self.species)}).items()}
        self.source = source
        self.leaf_classes = normalize_leaf_classes(leaf_classes, self.families)
        self.fallback_species = normalize_leaf_classes(fallback_species, self.species)

    @property
    def num_species(self) -> int:
        return len(self.species)

    @property
    def num_families(self) -> int:
        return len(self.families)

    @property
    def leaf_class_set(self) -> set:
        return set(self.leaf_classes)

    def is_leaf_coarse(self, name: Optional[str] = None, index: Optional[int] = None) -> bool:
        if name is not None:
            return str(name) in self.leaf_class_set
        if index is not None and 0 <= int(index) < len(self.families):
            return self.families[int(index)] in self.leaf_class_set
        return False

    def family_id_of_species(self, species_id: int) -> int:
        return self.species_to_family[int(species_id)]

    def map_species_ids(self, species_ids: Sequence[int]) -> List[int]:
        return [self.species_to_family[int(s)] for s in species_ids]

    def species_index_from_annotation(self, category_id: int, category_name: Optional[str] = None) -> int:
        if category_id in self.category_id_to_species:
            return self.category_id_to_species[category_id]
        if category_name is not None and category_name in self.species_name_to_id:
            return self.species_name_to_id[category_name]
        # Some datasets already store contiguous 0-based or 1-based ids.
        if 0 <= int(category_id) < self.num_species:
            return int(category_id)
        if 1 <= int(category_id) <= self.num_species:
            return int(category_id) - 1
        raise KeyError(
            f"Cannot map category_id={category_id!r} name={category_name!r} with hierarchy {self.source}"
        )

    def as_state(self) -> Dict[str, Any]:
        return {
            "families": self.families,
            "species": self.species,
            "species_to_family": self.species_to_family,
            "category_id_to_species": {str(k): v for k, v in self.category_id_to_species.items()},
            "species_name_to_id": self.species_name_to_id,
            "leaf_classes": list(self.leaf_classes),
            "fallback_species": list(self.fallback_species),
        }

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "Hierarchy":
        path = Path(path)
        data = _read_json(path)
        if isinstance(data, dict) and "species" in data and "families" in data:
            return cls._from_prepared(data, source=str(path))
        if isinstance(data, dict):
            try:
                name_map, leaves = split_name_map(data)
            except ValueError:
                name_map, leaves = None, None
            if name_map is not None and name_map and all(isinstance(v, str) for v in name_map.values()):
                return cls.from_name_map(
                    name_map,
                    source=str(path),
                    leaf_classes=leaves,
                    fallback_species=extract_fallback_species(data),
                )
        raise ValueError(f"Unsupported hierarchy file format: {path}")

    @classmethod
    def _from_prepared(cls, data: Dict[str, Any], source: Optional[str] = None) -> "Hierarchy":
        families = list(data["families"])
        family_name_to_id = {name: i for i, name in enumerate(families)}
        species_entries = data["species"]
        species: List[str] = []
        species_to_family: List[int] = []
        category_id_to_species: Dict[int, int] = {}
        species_name_to_id: Dict[str, int] = {}

        if species_entries and isinstance(species_entries[0], str):
            names = list(species_entries)
            raw_map = data.get("species_to_family", data.get("species_family"))
            if raw_map is None:
                raise ValueError("hierarchy.json is missing species_to_family")
            for i, name in enumerate(names):
                species.append(name)
                fam = raw_map[name] if isinstance(raw_map, dict) else raw_map[i]
                fam_id = family_name_to_id[fam] if isinstance(fam, str) else int(fam)
                species_to_family.append(fam_id)
                species_name_to_id[name] = i
            if "category_id_to_species" in data:
                category_id_to_species = {int(k): int(v) for k, v in data["category_id_to_species"].items()}
            elif "coco_ids" in data:
                category_id_to_species = {int(cid): i for i, cid in enumerate(data["coco_ids"])}
        else:
            for i, item in enumerate(species_entries):
                name = item["name"]
                family = item.get("family", item.get("family_name"))
                if "family_id" in item:
                    fam_id = int(item["family_id"])
                else:
                    if family not in family_name_to_id:
                        family_name_to_id[family] = len(families)
                        families.append(family)
                    fam_id = family_name_to_id[family]
                species.append(name)
                species_to_family.append(fam_id)
                species_name_to_id[name] = i
                if "category_id" in item:
                    category_id_to_species[int(item["category_id"])] = i

        return cls(
            families=families,
            species=species,
            species_to_family=species_to_family,
            category_id_to_species=category_id_to_species,
            species_name_to_id=species_name_to_id,
            source=source,
            leaf_classes=data.get("leaf_classes"),
            fallback_species=extract_fallback_species(data),
        )

    @classmethod
    def from_name_map(
        cls,
        name_map: Dict[str, str],
        source: Optional[str] = None,
        family_order: Optional[Sequence[str]] = None,
        leaf_classes: Optional[Sequence[str]] = None,
        fallback_species: Optional[Sequence[str]] = None,
    ) -> "Hierarchy":
        species = list(name_map.keys())
        families = resolve_coarse_names(set(name_map.values()), explicit_order=family_order)
        family_name_to_id = {name: i for i, name in enumerate(families)}
        species_to_family = [family_name_to_id[name_map[s]] for s in species]
        species_name_to_id = {s: i for i, s in enumerate(species)}
        return cls(
            families=families,
            species=species,
            species_to_family=species_to_family,
            species_name_to_id=species_name_to_id,
            source=source,
            leaf_classes=leaf_classes,
            fallback_species=fallback_species,
        )

    def to_prepared_dict(self) -> Dict[str, Any]:
        return {
            "families": self.families,
            "leaf_classes": list(self.leaf_classes),
            "fallback_species": list(self.fallback_species),
            "species": [
                {
                    "name": name,
                    "family": self.families[self.species_to_family[i]],
                    "family_id": self.species_to_family[i],
                    **({"category_id": cid} if (cid := _reverse_lookup(self.category_id_to_species, i)) is not None else {}),
                }
                for i, name in enumerate(self.species)
            ],
            "species_to_family": self.species_to_family,
            "category_id_to_species": {str(k): v for k, v in self.category_id_to_species.items()},
        }


def _reverse_lookup(mapping: Dict[int, int], species_id: int) -> Optional[int]:
    for k, v in mapping.items():
        if v == species_id:
            return k
    return None




def resolve_hierarchy_path(
    hier_file: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve a hierarchy JSON path from cwd, the config file, or ecdetseg/."""
    hier_file = Path(hier_file)
    candidates = [hier_file]
    if not hier_file.is_absolute():
        candidates.append(Path.cwd() / hier_file)
        if config_path:
            cfg_dir = Path(config_path).resolve().parent
            candidates.append(cfg_dir / hier_file)
            candidates.append(cfg_dir / hier_file.name)
        ecdetseg_root = Path(__file__).resolve().parents[2]
        candidates.append(ecdetseg_root / hier_file)
        parts = hier_file.parts
        if parts and parts[0] == ".":
            candidates.append(ecdetseg_root.joinpath(*parts[1:]))
        candidates.append(ecdetseg_root / "configs" / "dataset" / hier_file.name)

    seen = set()
    unique = []
    for cand in candidates:
        key = str(cand)
        if key in seen:
            continue
        seen.add(key)
        unique.append(cand)
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Cannot find hierarchy file {hier_file}. Looked in: "
        + ", ".join(str(p) for p in unique)
    )


def display_names_from_yaml_cfg(
    yaml_cfg: Dict[str, Any],
    config_path: Optional[Union[str, Path]] = None,
) -> Tuple[Dict[int, str], Dict[int, str], Tuple[str, ...], Tuple[str, ...]]:
    """Load species/coarse display names, leaf_classes, and fallback_species.

    ``yaml_cfg['leaf_classes']`` and ``yaml_cfg['fallback_species']`` (or
    ``unknown_species``), if set, override the lists stored in the hierarchy file.
    Official configs without ``hierarchy_file`` return empty name maps and empty
    fallback/leaf lists unless those keys are set in the yaml itself.
    """
    yaml_cfg = yaml_cfg or {}
    hier_file = yaml_cfg.get("hierarchy_file")
    leaves_cfg = yaml_cfg.get("leaf_classes")
    fallback_cfg = yaml_cfg.get("fallback_species")
    if fallback_cfg is None:
        fallback_cfg = yaml_cfg.get("unknown_species")
    if not hier_file:
        return {}, {}, tuple(leaves_cfg or ()), tuple(fallback_cfg or ())
    hier = Hierarchy.from_file(resolve_hierarchy_path(hier_file, config_path))
    leaves = leaves_cfg if leaves_cfg is not None else hier.leaf_classes
    fallback = fallback_cfg if fallback_cfg is not None else hier.fallback_species
    return (
        {i: n for i, n in enumerate(hier.species)},
        {i: n for i, n in enumerate(hier.families)},
        tuple(leaves),
        tuple(fallback),
    )


def species_to_family_name_map_from_yaml_cfg(
    yaml_cfg: Dict[str, Any],
    config_path: Optional[Union[str, Path]] = None,
) -> Dict[str, str]:
    """Species display name -> coarse display name, or empty if no hierarchy_file."""
    yaml_cfg = yaml_cfg or {}
    hier_file = yaml_cfg.get("hierarchy_file")
    if not hier_file:
        return {}
    hier = Hierarchy.from_file(resolve_hierarchy_path(hier_file, config_path))
    return {
        hier.species[i]: hier.families[hier.species_to_family[i]]
        for i in range(len(hier.species))
        if 0 <= hier.species_to_family[i] < len(hier.families)
    }


def known_species_thresh_from_yaml_cfg(yaml_cfg: Optional[Dict[str, Any]]) -> Optional[float]:
    """Read ``known_species_thresh`` when set; otherwise ``None`` (caller may default)."""
    if not yaml_cfg or yaml_cfg.get("known_species_thresh") is None:
        return None
    return float(yaml_cfg["known_species_thresh"])


def load_hierarchy(path: Union[str, Path]) -> Hierarchy:
    return Hierarchy.from_file(path)
