import argparse
import csv
import re
from pathlib import Path


_STRIP_RE = re.compile(
    r"""[\s\t\n\r\f\v\u3000'\"”“‘’`~!@#$%^&*()_+\-={}|[\]\\:;<>?,./，。！？、；：（）《》【】]+"""
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit en-zh parallel CSV and emit rows that look suspicious for manual review."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=Path("data/train.eng-zho.csv"),
        help="Input CSV path (columns: source,target).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/review_candidates.csv"),
        help="Output CSV path for review candidates.",
    )
    parser.add_argument(
        "--max-clean-len",
        type=int,
        default=3,
        help="Flag targets whose length (after stripping punctuation/spaces) is <= this value.",
    )
    parser.add_argument(
        "--flag-no-cjk",
        action="store_true",
        help="Also flag targets that contain no CJK Unified Ideographs characters.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="If >0, cap the number of emitted rows.",
    )
    return parser.parse_args()


def _has_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


def _clean_len(text: str) -> int:
    return len(_STRIP_RE.sub("", text))


def main() -> None:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    flagged = 0
    reasons_count: dict[str, int] = {}

    with args.input_csv.open("r", encoding="utf-8", newline="") as fin, args.output_csv.open(
        "w", encoding="utf-8", newline=""
    ) as fout:
        reader = csv.DictReader(fin)
        if reader.fieldnames is None:
            raise ValueError(f"Empty input file: {args.input_csv}")
        if "source" not in reader.fieldnames or "target" not in reader.fieldnames:
            raise ValueError(
                f"Input must contain columns source,target; found: {reader.fieldnames}"
            )

        writer = csv.DictWriter(
            fout, fieldnames=["row_index", "source", "target", "reason"]
        )
        writer.writeheader()

        for idx, row in enumerate(reader, start=1):
            total += 1
            source = row.get("source") or ""
            target = row.get("target") or ""

            reasons: list[str] = []
            clen = _clean_len(target)
            if clen <= args.max_clean_len:
                reasons.append(f"short_target(clean_len={clen})")
            if args.flag_no_cjk and not _has_cjk(target):
                reasons.append("no_cjk")

            if not reasons:
                continue

            flagged += 1
            reason_str = "|".join(reasons)
            reasons_count[reason_str] = reasons_count.get(reason_str, 0) + 1
            writer.writerow(
                {
                    "row_index": idx,
                    "source": source,
                    "target": target,
                    "reason": reason_str,
                }
            )

            if args.max_rows and args.max_rows > 0 and flagged >= args.max_rows:
                break

    print(f"Audited: {args.input_csv} (rows={total}, flagged={flagged})")
    if reasons_count:
        print("Top reasons:")
        for k, v in sorted(reasons_count.items(), key=lambda x: x[1], reverse=True)[:10]:
            print(f"- {k}: {v}")
    print(f"Wrote: {args.output_csv}")


if __name__ == "__main__":
    main()
