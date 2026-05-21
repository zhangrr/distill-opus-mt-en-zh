import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply manual en->zh corrections to parallel CSV files (columns: source,target)."
    )
    parser.add_argument(
        "--input-csv",
        action="append",
        type=Path,
        default=[],
        help="Input CSV path to patch. Can be passed multiple times.",
    )
    parser.add_argument(
        "--corrections-csv",
        type=Path,
        default=Path("data/manual_corrections.csv"),
        help="Corrections CSV path (columns: source,target).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input CSV file(s) in place.",
    )
    parser.add_argument(
        "--suffix",
        default=".cleaned",
        help="Output suffix when not using --in-place (default: .cleaned).",
    )
    parser.add_argument(
        "--fail-if-missing",
        action="store_true",
        help="Exit with non-zero if any correction sources are not found in a given input.",
    )
    return parser.parse_args()


def load_corrections(path: Path) -> dict[str, str]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty corrections file: {path}")
        required = {"source", "target"}
        if not required.issubset(set(reader.fieldnames)):
            raise ValueError(
                f"Corrections file must contain columns {sorted(required)}; found: {reader.fieldnames}"
            )
        mapping: dict[str, str] = {}
        for row in reader:
            source = (row.get("source") or "").strip()
            target = (row.get("target") or "").strip()
            if not source:
                continue
            mapping[source] = target
    if not mapping:
        raise ValueError(f"No corrections loaded from: {path}")
    return mapping


def apply_one(
    input_path: Path,
    output_path: Path,
    corrections: dict[str, str],
    *,
    fail_if_missing: bool,
) -> None:
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    matched = 0
    changed = 0
    seen_sources: set[str] = set()
    total = 0

    with input_path.open("r", encoding="utf-8", newline="") as fin, tmp_path.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"Empty input file: {input_path}")
        if "source" not in reader.fieldnames or "target" not in reader.fieldnames:
            raise ValueError(
                f"Input must contain columns source,target; found: {reader.fieldnames}"
            )
        writer = csv.DictWriter(fout, fieldnames=reader.fieldnames)
        writer.writeheader()

        for row in reader:
            total += 1
            source = (row.get("source") or "").strip()
            if source in corrections:
                matched += 1
                seen_sources.add(source)
                new_target = corrections[source]
                if row.get("target") != new_target:
                    row["target"] = new_target
                    changed += 1
            writer.writerow(row)

    missing = sorted(set(corrections.keys()) - seen_sources)
    if missing:
        msg = f"Missing {len(missing)} correction source(s) in {input_path}: {missing[:10]}"
        if len(missing) > 10:
            msg += " ..."
        if fail_if_missing:
            raise RuntimeError(msg)
        print("WARN:", msg)

    tmp_path.replace(output_path)
    print(
        f"Patched: {input_path} -> {output_path} (rows={total}, matched={matched}, changed={changed})"
    )


def main() -> None:
    args = parse_args()
    inputs: list[Path] = args.input_csv
    if not inputs:
        raise ValueError("No --input-csv provided.")

    corrections = load_corrections(args.corrections_csv)
    print(f"Loaded corrections: {args.corrections_csv} ({len(corrections)} rules)")

    for input_path in inputs:
        if args.in_place:
            output_path = input_path
        else:
            output_path = input_path.with_name(input_path.stem + args.suffix + input_path.suffix)
        apply_one(
            input_path,
            output_path,
            corrections,
            fail_if_missing=args.fail_if_missing,
        )


if __name__ == "__main__":
    main()

