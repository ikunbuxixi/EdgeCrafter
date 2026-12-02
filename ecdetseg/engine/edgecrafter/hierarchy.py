"""Helpers for species-to-family (coarse/fine) hierarchical detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union


def _read_json(path: Union[str, Path]) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Hierarchy:
    """Maps a fine species label to a coarse family label.

    Supported files:
    - Simple map: ``{"黄鼬": "鼬科", ...}`` (species name -> family name)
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
    ) -> None:
        self.families = list(families)
        self.species = list(species)
        if len(species_to_family) != len(self.species):
            raise ValueError("species_to_family must have one entry per species")
        self.species_to_family = [int(x) for x in species_to_family]
        self.category_id_to_species = {int(k): int(v) for k, v in (category_id_to_species or {}).items()}
        self.species_name_to_id = {str(k): int(v) for k, v in (species_name_to_id or {n: i for i, n in enumerate(self.species)}).items()}
        self.source = source

    @property
    def num_species(self) -> int:
        return len(self.species)

    @property
    def num_families(self) -> int:
        return len(self.families)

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
        }

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "Hierarchy":
        path = Path(path)
        data = _read_json(path)
        if isinstance(data, dict) and "species" in data and "families" in data:
            return cls._from_prepared(data, source=str(path))
        if isinstance(data, dict) and data and all(isinstance(v, str) for v in data.values()):
            return cls.from_name_map(data, source=str(path))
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
        )

    @classmethod
    def from_name_map(cls, name_map: Dict[str, str], source: Optional[str] = None) -> "Hierarchy":
        species = list(name_map.keys())
        families = sorted(set(name_map.values()), key=lambda x: (x, ))
        family_name_to_id = {name: i for i, name in enumerate(families)}
        species_to_family = [family_name_to_id[name_map[s]] for s in species]
        species_name_to_id = {s: i for i, s in enumerate(species)}
        return cls(
            families=families,
            species=species,
            species_to_family=species_to_family,
            species_name_to_id=species_name_to_id,
            source=source,
        )

    def to_prepared_dict(self) -> Dict[str, Any]:
        return {
            "families": self.families,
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


def load_hierarchy(path: Union[str, Path]) -> Hierarchy:
    return Hierarchy.from_file(path)
