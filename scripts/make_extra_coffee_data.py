import argparse
import csv
from pathlib import Path

import ctranslate2
import sentencepiece as spm


PHRASES = [
    "give me a cup of latte",
    "give me a cup of coffee",
    "give me a cup of caffe",
    "give me a cup of café",
    "give me a cup of caffè",
    "give me a cup of cappuccino",
    "give me a cup of espresso",
    "give me a cup of tea",
    "give a cup of coffe",
    "give me a cup of coffe",
    "I want a latte",
    "I'd like a latte",
    "I would like a latte",
    "Can I have a latte?",
    "A latte, please.",
    "One latte, please.",
    "Latte, please.",
    "Give me a latte.",
    "Please give me a latte.",
    "Please give me a cup of latte.",
    "I'd like a cup of latte.",
    "Can I get a latte?",
    "I want coffee.",
    "coffee, please.",
    "I'd like a coffee.",
    "I want a cup of coffee.",
    "Please give me a cup of coffee.",
    "Can I have a cup of coffee?",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a small coffee/latte augmentation CSV using a teacher CT2 en->zh model."
    )
    parser.add_argument(
        "--teacher-ct2-dir",
        type=Path,
        default=Path("outputs/teacher-en-zh-ct2-int8-full"),
        help="Teacher CTranslate2 model directory (must contain source.spm/target.spm).",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("data/extra.coffee.csv"),
        help="Output CSV path (columns: source,target).",
    )
    parser.add_argument(
        "--repeat",
        type=int,
        default=500,
        help="Repeat each pair N times for oversampling (default: 500).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for CTranslate2.",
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
        help="Computation type for CTranslate2.",
    )
    parser.add_argument("--beam-size", type=int, default=4)
    parser.add_argument("--max-decoding-length", type=int, default=64)
    return parser.parse_args()


def load_sentencepiece(path: Path) -> spm.SentencePieceProcessor:
    return spm.SentencePieceProcessor(model_file=str(path))


def translate(
    translator: ctranslate2.Translator,
    sp_source: spm.SentencePieceProcessor,
    sp_target: spm.SentencePieceProcessor,
    text: str,
    *,
    beam_size: int,
    max_decoding_length: int,
) -> str:
    source_tokens = sp_source.encode(text, out_type=str)
    source_tokens.append("</s>")
    result = translator.translate_batch(
        [source_tokens],
        beam_size=beam_size,
        max_decoding_length=max_decoding_length,
    )[0]

    tokens = result.hypotheses[0]
    cleaned = []
    for token in tokens:
        if token in {"</s>", "<pad>"}:
            continue
        if token.startswith(">>") and token.endswith("<<"):
            continue
        cleaned.append(token)
    return sp_target.decode(cleaned)


def main() -> None:
    args = parse_args()
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    model_dir = args.teacher_ct2_dir
    sp_source = load_sentencepiece(model_dir / "source.spm")
    sp_target = load_sentencepiece(model_dir / "target.spm")

    try:
        translator = ctranslate2.Translator(
            str(model_dir), device=args.device, compute_type=args.compute_type
        )
    except Exception:
        translator = ctranslate2.Translator(str(model_dir), device=args.device)

    pairs: list[tuple[str, str]] = []
    for phrase in PHRASES:
        zh = translate(
            translator,
            sp_source,
            sp_target,
            phrase,
            beam_size=args.beam_size,
            max_decoding_length=args.max_decoding_length,
        )
        pairs.append((phrase, zh))

    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "target"])
        writer.writeheader()
        for _ in range(max(1, args.repeat)):
            for source, target in pairs:
                writer.writerow({"source": source, "target": target})

    print(f"Wrote: {args.output_csv} ({len(pairs) * max(1, args.repeat)} rows)")
    print("Examples:")
    for source, target in pairs[:5]:
        print(f"- {source} -> {target}")


if __name__ == "__main__":
    main()

