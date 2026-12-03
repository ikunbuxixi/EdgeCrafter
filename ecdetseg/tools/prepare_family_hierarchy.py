#!/usr/bin/env python3
"""Build a species-to-coarse hierarchy file for hierarchical ECDet.

The coarse layer can be families (科) or abstract groups (鸟 / 兽 / 人).
Leaf coarse classes (currently 人) are stored in the map/hierarchy as
``leaf_classes`` and are not hardcoded in the model or visualizer.

Examples (run from ecdetseg/):

  # 1) Build the default 鸟/兽/人 group map from the 35-family reference map
  python tools/prepare_family_hierarchy.py \
    --from-family-map configs/dataset/wildlife_family_map.json \
    --output configs/dataset/wildlife_group_map.json

  # 2) Generate a template from COCO annotations (values are null, fill in coarse names)
  python tools/prepare_family_hierarchy.py --annotations train.json --template --output group_map.json

  # 3) Turn a filled name map plus annotations into hierarchy.json
  #    Always regenerate from *your* COCO train json so category_id aligns,
  #    especially after adding the 人 category (or after changing leaf_classes).
  python tools/prepare_family_hierarchy.py \
    --annotations train.json \
    --group-map configs/dataset/wildlife_group_map.json \
    --output configs/dataset/wildlife_hierarchy.json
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
resolve_coarse_names = _mod.resolve_coarse_names
split_name_map = _mod.split_name_map
extract_fallback_species = _mod.extract_fallback_species
DEFAULT_GROUP_ORDER = list(_mod.DEFAULT_GROUP_ORDER)
DEFAULT_LEAF_CLASSES = list(_mod.DEFAULT_LEAF_CLASSES)

# Bird families present in wildlife_family_map.json. 鸿鸯科 is kept as an
# alias in case a later map uses that name; the reference map's fourth bird
# family is 鸱鸮科 (短耳鸮).
DEFAULT_BIRD_FAMILIES = frozenset({"噪鹛科", "河乌科", "鸦科", "鸱鸮科", "鸿鸯科"})
PERSON_NAME = "人"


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


def family_name_to_group(family: str, bird_families=DEFAULT_BIRD_FAMILIES) -> str:
    if family == PERSON_NAME:
        return PERSON_NAME
    if family in bird_families:
        return "鸟"
    return "兽"


def build_group_map(family_map: dict, bird_families=DEFAULT_BIRD_FAMILIES, add_person: bool = True) -> dict:
    group_map = {}
    for species, family in family_map.items():
        if species == PERSON_NAME:
            group_map[species] = PERSON_NAME
        else:
            if not family:
                raise ValueError(f"Missing family for species: {species}")
            group_map[species] = family_name_to_group(str(family), bird_families)
    if add_person and PERSON_NAME not in group_map:
        group_map[PERSON_NAME] = PERSON_NAME
    return group_map


def structured_group_map(name_map: dict, leaf_classes, fallback_species=None) -> dict:
    obj = {
        "leaf_classes": list(leaf_classes or []),
        "map": name_map,
    }
    if fallback_species:
        obj["fallback_species"] = list(fallback_species)
    return obj


def build_hierarchy(cats, name_map: dict, family_order=None, leaf_classes=None, fallback_species=None) -> Hierarchy:
    missing = [cat["name"] for cat in cats if not name_map.get(cat["name"])]
    if missing:
        raise ValueError("These category names have no coarse class in the map: " + ", ".join(missing[:20]))
    # Keep annotation order (by COCO id) so category ids stay aligned with the dataset.
    species = [cat["name"] for cat in cats]
    families = resolve_coarse_names({name_map[name] for name in species}, explicit_order=family_order)
    family_name_to_id = {name: i for i, name in enumerate(families)}
    species_to_family = [family_name_to_id[name_map[name]] for name in species]
    category_id_to_species = {int(cat["id"]): i for i, cat in enumerate(cats)}
    species_name_to_id = {name: i for i, name in enumerate(species)}
    return Hierarchy(
        families=families,
        species=species,
        species_to_family=species_to_family,
        category_id_to_species=category_id_to_species,
        species_name_to_id=species_name_to_id,
        leaf_classes=leaf_classes,
        fallback_species=fallback_species,
    )


def _parse_list(value: str):
    if not value:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def main():
    parser = argparse.ArgumentParser(
        description="Prepare a species-to-coarse (group or family) hierarchy for ECDet"
    )
    parser.add_argument("--annotations", type=Path, help="COCO instances json with the full category list")
    parser.add_argument("--family-map", type=Path, help="JSON map of species name -> coarse name (family or group)")
    parser.add_argument("--group-map", type=Path, help="Alias of --family-map, for 鸟/兽/人 maps")
    parser.add_argument(
        "--from-family-map",
        type=Path,
        help="Convert a 科-level species map into a 鸟/兽/人 group map and write it to --output",
    )
    parser.add_argument("--template", action="store_true", help="Write a name-map template to fill in")
    parser.add_argument(
        "--add-person",
        dest="add_person",
        action="store_true",
        default=True,
        help="When converting a family map, append 人 → 人 (default)",
    )
    parser.add_argument(
        "--no-add-person",
        dest="add_person",
        action="store_false",
        help="Do not append 人 when converting a family map",
    )
    parser.add_argument(
        "--coarse-order",
        type=str,
        default=None,
        help="Comma-separated coarse class order, e.g. 鸟,兽,人 (default: 鸟,兽,人 when those are the classes)",
    )
    parser.add_argument(
        "--leaf-classes",
        type=str,
        default=None,
        help="Comma-separated coarse classes treated as leaves at inference (e.g. 人 or 人,鸟). "
             "Overrides leaf_classes stored in a structured group map. "
             "When converting a family map, defaults to 人.",
    )
    parser.add_argument(
        "--fallback-species",
        type=str,
        default=None,
        help="Comma-separated species visualized as their coarse class only (e.g. 其他). "
             "Overrides fallback_species stored in a structured group map.",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    family_order = _parse_list(args.coarse_order)
    cli_leaves = _parse_list(args.leaf_classes)
    cli_fallback = _parse_list(args.fallback_species)

    if args.from_family_map is not None:
        with open(args.from_family_map, "r", encoding="utf-8") as f:
            family_map = json.load(f)
        group_map = build_group_map(family_map, add_person=args.add_person)
        if cli_leaves is not None:
            leaves = cli_leaves
        elif args.add_person:
            leaves = list(DEFAULT_LEAF_CLASSES)
        else:
            leaves = []
        write_json(args.output, structured_group_map(group_map, leaves, fallback_species=cli_fallback))
        counts = {}
        for v in group_map.values():
            counts[v] = counts.get(v, 0) + 1
        summary = ", ".join(f"{k}={counts[k]}" for k in resolve_coarse_names(counts, family_order))
        print(
            f"Wrote group map with {len(group_map)} species ({summary}), "
            f"leaf_classes={leaves} to {args.output}"
        )
        return

    name_map_path = args.group_map or args.family_map

    if args.template:
        if args.annotations is None:
            parser.error("--template requires --annotations")
        cats = load_coco_categories(args.annotations)
        write_json(args.output, build_template(cats))
        print(f"Wrote template with {len(cats)} categories to {args.output}")
        return

    if name_map_path is None:
        parser.error("provide --group-map / --family-map, or use --template / --from-family-map")

    with open(name_map_path, "r", encoding="utf-8") as f:
        raw_map = json.load(f)
    name_map, file_leaves = split_name_map(raw_map)
    leaves = cli_leaves if cli_leaves is not None else (file_leaves or [])
    file_fallback = extract_fallback_species(raw_map)
    fallback = cli_fallback if cli_fallback is not None else file_fallback

    if args.annotations is not None:
        cats = load_coco_categories(args.annotations)
        hier = build_hierarchy(
            cats, name_map, family_order=family_order, leaf_classes=leaves, fallback_species=fallback
        )
    else:
        nulls = [k for k, v in name_map.items() if not v]
        if nulls:
            raise ValueError("name map still has empty values, e.g. " + ", ".join(nulls[:10]))
        hier = Hierarchy.from_name_map(
            name_map,
            source=str(name_map_path),
            family_order=family_order,
            leaf_classes=leaves,
            fallback_species=fallback,
        )

    write_json(args.output, hier.to_prepared_dict())
    print(
        f"Wrote hierarchy with {hier.num_species} species and {hier.num_families} coarse classes "
        f"({', '.join(hier.families)}), leaf_classes={hier.leaf_classes}, "
        f"fallback_species={hier.fallback_species} to {args.output}"
    )


if __name__ == "__main__":
    main()
