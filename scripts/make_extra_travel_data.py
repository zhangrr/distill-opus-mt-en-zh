import argparse
import csv
import random
import re
from dataclasses import dataclass
from pathlib import Path

NAME_ZH = {
    "Tom": "汤姆",
    "Mary": "玛丽",
    "John": "约翰",
    "Alice": "爱丽丝",
    "Bob": "鲍勃",
    "David": "大卫",
    "Emma": "艾玛",
    "Sophia": "索菲娅",
    "Michael": "迈克尔",
    "Sarah": "莎拉",
    "James": "詹姆斯",
    "Olivia": "奥利维亚",
    "Daniel": "丹尼尔",
    "Emily": "艾米丽",
}

PLACE_ZH = {
    "New York": "纽约",
    "Los Angeles": "洛杉矶",
    "San Francisco": "旧金山",
    "Seattle": "西雅图",
    "Chicago": "芝加哥",
    "Boston": "波士顿",
    "London": "伦敦",
    "Paris": "巴黎",
    "Berlin": "柏林",
    "Rome": "罗马",
    "Tokyo": "东京",
    "Seoul": "首尔",
    "Beijing": "北京",
    "Shanghai": "上海",
    "Hong Kong": "香港",
    "Singapore": "新加坡",
    "Sydney": "悉尼",
    "Toronto": "多伦多",
}

NAMES = list(NAME_ZH)
PLACES = list(PLACE_ZH)

MONTHS = [
    ("Jan", 1),
    ("Feb", 2),
    ("Mar", 3),
    ("Apr", 4),
    ("May", 5),
    ("Jun", 6),
    ("Jul", 7),
    ("Aug", 8),
    ("Sep", 9),
    ("Oct", 10),
    ("Nov", 11),
    ("Dec", 12),
]

MONTH_TO_NUM = {name: num for name, num in MONTHS}
ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
SLASH_DATE_RE = re.compile(r"^(\d{4})/(\d{2})/(\d{2})$")
LONG_DATE_RE = re.compile(r"^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) (\d{1,2}), (\d{4})$")
TIME_24H_RE = re.compile(r"^(\d{2}):(\d{2})$")
TIME_AMPM_RE = re.compile(r"^(\d{1,2}):(\d{2})(am|pm)$", re.IGNORECASE)


@dataclass(frozen=True)
class GenConfig:
    year_start: int
    year_end: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate travel/daily robustness augmentation CSV with rule-based "
            "Chinese targets. Legacy CT2 arguments are kept for CLI compatibility."
        )
    )
    parser.add_argument(
        "--teacher-ct2-dir",
        type=Path,
        default=Path("outputs/teacher-en-zh-ct2-fp32"),
        help=(
            "Unused compatibility option kept for older commands."
        ),
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/extra.travel.csv"),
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
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Unused compatibility option kept for older commands.",
    )
    parser.add_argument(
        "--compute-type",
        default="auto",
        choices=[
            "default",
            "auto",
            "int8",
            "int8_float32",
            "int8_float16",
            "int8_bfloat16",
            "int16",
            "float16",
            "bfloat16",
            "float32",
        ],
        help="Unused compatibility option kept for older commands.",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=4,
        help="Unused compatibility option kept for older commands.",
    )
    parser.add_argument(
        "--max-decoding-length",
        type=int,
        default=64,
        help="Unused compatibility option kept for older commands.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Unused compatibility option kept for older commands.",
    )
    return parser.parse_args()


def _rand_date(rng: random.Random, cfg: GenConfig) -> tuple[str, str, str]:
    year = rng.randint(cfg.year_start, cfg.year_end)
    month_name, month_num = rng.choice(MONTHS)
    day = rng.randint(1, 28)

    styles = [
        f"{year}-{month_num:02d}-{day:02d}",
        f"{month_name} {day}, {year}",
        f"{year}/{month_num:02d}/{day:02d}",
    ]
    return styles[0], styles[1], styles[2]


def _rand_time(rng: random.Random) -> tuple[str, str]:
    hour24 = rng.randint(0, 23)
    minute = rng.choice([0, 5, 10, 15, 20, 30, 40, 45, 50, 55])
    hour12 = hour24 % 12
    if hour12 == 0:
        hour12 = 12
    ampm = "am" if hour24 < 12 else "pm"
    return f"{hour24:02d}:{minute:02d}", f"{hour12}:{minute:02d}{ampm}"


def format_date_zh(date_text: str) -> str:
    if match := ISO_DATE_RE.fullmatch(date_text):
        year, month, day = match.groups()
    elif match := SLASH_DATE_RE.fullmatch(date_text):
        year, month, day = match.groups()
    elif match := LONG_DATE_RE.fullmatch(date_text):
        month_name, day, year = match.groups()
        month = str(MONTH_TO_NUM[month_name])
    else:
        raise ValueError(f"Unsupported date format: {date_text}")
    return f"{int(year)}年{int(month)}月{int(day)}日"


def format_time_zh(time_text: str) -> str:
    if match := TIME_24H_RE.fullmatch(time_text):
        hour, minute = match.groups()
        return f"{int(hour):02d}:{minute}"

    if match := TIME_AMPM_RE.fullmatch(time_text):
        hour_text, minute, suffix = match.groups()
        hour = int(hour_text)
        suffix = suffix.lower()
        if suffix == "am":
            hour = 0 if hour == 12 else hour
        else:
            hour = hour if hour == 12 else hour + 12
        return f"{hour:02d}:{minute}"

    raise ValueError(f"Unsupported time format: {time_text}")


def render_go_trip(name: str, place: str, date_text: str) -> tuple[str, str]:
    source = f"{name} is going to {place} on {date_text}."
    target = f"{NAME_ZH[name]}{format_date_zh(date_text)}去{PLACE_ZH[place]}。"
    return source, target


def render_flight_departure(flight: str, time_text: str, date_text: str) -> tuple[str, str]:
    source = f"My flight {flight} departs at {time_text} on {date_text}."
    target = f"我的{flight}航班将于{format_date_zh(date_text)}{format_time_zh(time_text)}起飞。"
    return source, target


def render_gate_meeting(gate: str, time_text: str) -> tuple[str, str]:
    source = f"Meet me at gate {gate} at {time_text}."
    target = f"请在{format_time_zh(time_text)}到{gate}登机口和我见面。"
    return source, target


def render_room_number(room: str) -> tuple[str, str]:
    source = f"The room number is {room}."
    target = f"房间号是{room}。"
    return source, target


def render_ticket_request(people: int, date_text: str) -> tuple[str, str]:
    ticket_word = "ticket" if people == 1 else "tickets"
    source = f"I need {people} {ticket_word} for {date_text}."
    target = f"我需要{people}张{format_date_zh(date_text)}的票。"
    return source, target


def render_price(price: str) -> tuple[str, str]:
    source = f"The price is ${price}."
    target = f"价格是{price}美元。"
    return source, target


def render_reservation(ref: str) -> tuple[str, str]:
    source = f"My reservation number is {ref}."
    target = f"我的预订编号是{ref}。"
    return source, target


def render_booking_change(date_text: str) -> tuple[str, str]:
    source = f"Please change my booking to {date_text}."
    target = f"请把我的预订改到{format_date_zh(date_text)}。"
    return source, target


def render_arrival(place: str, time_text: str) -> tuple[str, str]:
    source = f"I will arrive in {place} at {time_text}."
    target = f"我将于{format_time_zh(time_text)}抵达{PLACE_ZH[place]}。"
    return source, target


def generate_examples(n: int, *, seed: int) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    cfg = GenConfig(year_start=2025, year_end=2027)

    examples: dict[str, str] = {}
    while len(examples) < n:
        name = rng.choice(NAMES)
        place = rng.choice(PLACES)
        date_iso, date_long, date_us = _rand_date(rng, cfg)
        time_24h, time_ampm = _rand_time(rng)

        flight = f"{rng.choice(['AA','DL','UA','BA','AF','LH','NH'])}{rng.randint(1, 9999)}"
        gate = f"{rng.choice(list('ABCDE'))}{rng.randint(1, 30)}"
        room = f"{rng.randint(1, 30)}{rng.randint(0, 9)}{rng.randint(0, 9)}"
        people = rng.randint(1, 6)
        price = f"{rng.randint(3, 199)}.{rng.randint(0, 99):02d}"
        ref = str(rng.randint(100000, 999999))

        renderers = [
            render_go_trip(name, place, date_iso),
            render_go_trip(name, place, date_long),
            render_go_trip(name, place, date_us),
            render_flight_departure(flight, time_24h, date_iso),
            render_flight_departure(flight, time_ampm, date_long),
            render_gate_meeting(gate, time_24h),
            render_room_number(room),
            render_ticket_request(people, date_iso),
            render_price(price),
            render_reservation(ref),
            render_booking_change(date_iso),
            render_arrival(place, time_24h),
        ]
        source, target = rng.choice(renderers)
        examples[source] = target

    return sorted(examples.items())


def main() -> None:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    # Teacher CT2 output produced unstable dates such as "2026 -10 -13".
    # These travel templates are fully synthetic, so direct target rendering is
    # more reliable and preserves dates, times, codes, and numbers exactly.
    pairs = generate_examples(args.num_examples, seed=args.seed)

    repeat = max(1, args.repeat)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target"])
        writer.writeheader()
        for _ in range(repeat):
            for source, target in pairs:
                writer.writerow({"source": source, "target": target})

    print(f"Wrote: {args.output_csv} ({len(pairs) * repeat} rows, {len(pairs)} unique)")
    print("Examples:")
    for source, target in pairs[:8]:
        print(f"- {source} -> {target}")


if __name__ == "__main__":
    main()
