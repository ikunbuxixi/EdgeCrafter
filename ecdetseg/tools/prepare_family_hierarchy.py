#!/usr/bin/env python3
"""Build a species-to-family hierarchy file for hierarchical ECDet.

Examples (run from ecdetseg/):

  # 1) Generate a template from COCO annotations (values are null, fill in family names)
  python tools/prepare_family_hierarchy.py --annotations train.json --template --output family_map.json

  # 2) Turn a filled name map (species -> family) plus annotations into hierarchy.json
  python tools/prepare_family_hierarchy.py --annotations train.json --family-map family_map.json --output hierarchy.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import the module file directly so this script does not require torch.
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "hierarchy", ROOT / "engine" / "edgecrafter" / "hierarchy.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
Hierarchy = _mod.Hierarchy


def load_coco_categories(ann_file: Path):
    with open(ann_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    cats = sorted(data["categories"], key=lambda c: int(c["id"]))
    return cats


def write_json(path: Path, obj) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def build_template(cats):
    return {cat["name"]: None for cat in cats}


def build_hierarchy(cats, family_map: dict) -> Hierarchy:
    missing = [cat["name"] for cat in cats if not family_map.get(cat["name"])]
    extra = [name for name in family_map if name not in {c["name"] for c in cats}]
    if missing:
        raise ValueError("These category names have no family in the map: " + ", ".join(missing[:20]))
    # Keep annotation order (by COCO id) so category ids stay aligned with the dataset.
    species = [cat["name"] for cat in cats]
    families = sorted({family_map[name] for name in species})
    family_name_to_id = {name: i for i, name in enumerate(families)}
    species_to_family = [family_name_to_id[family_map[name]] for name in species]
    category_id_to_species = {int(cat["id"]): i for i, cat in enumerate(cats)}
    species_name_to_id = {name: i for i, name in enumerate(species)}
    return Hierarchy(
        families=families,
        species=species,
        species_to_family=species_to_family,
        category_id_to_species=category_id_to_species,
        species_name_to_id=species_name_to_id,
    )


def main():
    parser = argparse.ArgumentParser(description="Prepare a species/family hierarchy for ECDet")
    parser.add_argument("--annotations", type=Path, help="COCO instances json with the full category list")
    parser.add_argument("--family-map", type=Path, help="JSON map of species name -> family name")
    parser.add_argument("--template", action="store_true", help="Write a family-map template to fill in")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.template:
        if args.annotations is None:
            parser.error("--template requires --annotations")
        cats = load_coco_categories(args.annotations)
        write_json(args.output, build_template(cats))
        print(f"Wrote template with {len(cats)} species to {args.output}")
        return

    if args.family_map is None:
        parser.error("provide --family-map, or use --template")

    with open(args.family_map, "r", encoding="utf-8") as f:
        family_map = json.load(f)

    if args.annotations is not None:
        cats = load_coco_categories(args.annotations)
        hier = build_hierarchy(cats, family_map)
    else:
        nulls = [k for k, v in family_map.items() if not v]
        if nulls:
            raise ValueError("family map still has empty values, e.g. " + ", ".join(nulls[:10]))
        hier = Hierarchy.from_name_map(family_map, source=str(args.family_map))

    write_json(args.output, hier.to_prepared_dict())
    print(
        f"Wrote hierarchy with {hier.num_species} species and {hier.num_families} families to {args.output}"
    )


if __name__ == "__main__":
    main()
