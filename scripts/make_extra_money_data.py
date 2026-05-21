import argparse
import csv
import random
from pathlib import Path

_USD = "USD"
_USD_SYMBOL = "$"

FIXED_PAIRS: list[tuple[str, str]] = [
    ("The total is 19.99 USD.", "总额为19.99美元。"),
    ("Total: 19.99 USD.", "总计：19.99美元。"),
    ("The total is $19.99.", "总额为19.99美元。"),
    ("The price is $19.99.", "价格是19.99美元。"),
    ("Subtotal: 19.99 USD.", "小计：19.99美元。"),
    ("Tax is 1.60 USD.", "税费是1.60美元。"),
    ("Tip is 2.50 USD.", "小费是2.50美元。"),
    ("The change is $0.01.", "找零是0.01美元。"),
    ("The total is 0.99 USD.", "总额为0.99美元。"),
    ("The total is 10.00 USD.", "总额为10.00美元。"),
    ("The total is 100.00 USD.", "总额为100.00美元。"),
    ("The total is 1,234.56 USD.", "总额为1,234.56美元。"),
    ("The total is 19.99 dollars.", "总额为19.99美元。"),
    ("The total is 19.99 USD.", "总额为19.99美元。"),
    ("The total is 19.99 USD.", "总额为19.99美元。"),
]

SPECIAL_AMOUNTS = [
    "19.99",
    "9.99",
    "4.50",
    "0.99",
    "0.01",
    "1.00",
    "10.00",
    "12.34",
    "99.00",
    "100.00",
    "1,234.56",
    "19,999.99",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate money/decimal robustness augmentation CSV (synthetic targets, number-preserving)."
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/extra.money.csv"),
        help="Output CSV path (columns: source,target).",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=2000,
        help="Number of unique English sentences to generate before translation.",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=50,
        help="Repeat each translated pair N times for oversampling (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for template sampling.",
    )
    return parser.parse_args()

def _rand_amount(rng: random.Random) -> str:
    if rng.random() < 0.35:
        return rng.choice(SPECIAL_AMOUNTS)

    integer = rng.randint(0, 50000)
    if rng.random() < 0.2:
        decimal = 0
    else:
        decimal = rng.randint(1, 99)
    base = f"{integer}.{decimal:02d}"
    if rng.random() < 0.25:
        return f"{integer:,}.{decimal:02d}"
    return base


def _make_pair(rng: random.Random) -> tuple[str, str]:
    amount = _rand_amount(rng)
    tax = _rand_amount(rng)
    tip = _rand_amount(rng)
    subtotal = _rand_amount(rng)

    percent = f"{rng.randint(0, 80)}.{rng.randint(0, 9)}"

    templates: list[tuple[str, str]] = [
        (f"The total is {amount} {_USD}.", f"总额为{amount}美元。"),
        (f"Total: {amount} {_USD}.", f"总计：{amount}美元。"),
        (f"The price is {amount} {_USD}.", f"价格是{amount}美元。"),
        (f"It costs {amount} {_USD}.", f"价格为{amount}美元。"),
        (f"Can I pay {amount} {_USD} by card?", f"我可以刷卡支付{amount}美元吗？"),
        (f"Please charge {amount} {_USD} to my card.", f"请从我的卡中扣除{amount}美元。"),
        (f"Please refund {amount} {_USD}.", f"请退还{amount}美元。"),
        (f"The change is {amount} {_USD}.", f"找零是{amount}美元。"),
        (f"The total is {_USD_SYMBOL}{amount}.", f"总额为{amount}美元。"),
        (f"Total: {_USD_SYMBOL}{amount}.", f"总计：{amount}美元。"),
        (f"The price is {_USD_SYMBOL}{amount}.", f"价格是{amount}美元。"),
        (
            f"Subtotal: {_USD_SYMBOL}{subtotal}. Tax: {_USD_SYMBOL}{tax}. Total: {_USD_SYMBOL}{amount}.",
            f"小计：{subtotal}美元。税费：{tax}美元。总计：{amount}美元。",
        ),
        (
            f"Subtotal: {subtotal} {_USD}. Tax: {tax} {_USD}. Total: {amount} {_USD}.",
            f"小计：{subtotal}美元。税费：{tax}美元。总计：{amount}美元。",
        ),
        (f"Tip: {_USD_SYMBOL}{tip}.", f"小费：{tip}美元。"),
        (f"The discount is {percent}%.", f"折扣为{percent}%。"),
    ]
    return rng.choice(templates)


def generate_pairs(n: int, *, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    pairs: dict[str, str] = {}

    for src, tgt in FIXED_PAIRS:
        pairs[src] = tgt

    while len(pairs) < n:
        src, tgt = _make_pair(rng)
        pairs.setdefault(src, tgt)

    return sorted(pairs.items(), key=lambda x: x[0])


def main() -> None:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    pairs = generate_pairs(args.num_examples, seed=args.seed)

    repeat = max(1, args.repeat)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target"])
        writer.writeheader()
        for _ in range(repeat):
            for source, target in pairs:
                writer.writerow({"source": source, "target": target})

    print(f"Wrote: {args.output_csv} ({len(pairs) * repeat} rows, {len(pairs)} unique)")
    print("Examples:")
    for source, target in pairs[:12]:
        print(f"- {source} -> {target}")


if __name__ == "__main__":
    main()
