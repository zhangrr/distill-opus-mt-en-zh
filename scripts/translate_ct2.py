import argparse
from pathlib import Path

import ctranslate2
import sentencepiece as spm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive en->zh translation using a CTranslate2 Marian model."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("outputs/opus-mt-tiny-en-zh-ct2-int8"),
        help="Path to the CTranslate2 model directory.",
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
    parser.add_argument(
        "--text",
        default="",
        help="If set, translate this one sentence and exit (non-interactive).",
    )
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
    # Match MarianTokenizer behavior: append EOS.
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
    model_dir = args.model_dir

    sp_source = load_sentencepiece(model_dir / "source.spm")
    sp_target = load_sentencepiece(model_dir / "target.spm")

    try:
        translator = ctranslate2.Translator(
            str(model_dir),
            device=args.device,
            compute_type=args.compute_type,
        )
    except Exception:
        translator = ctranslate2.Translator(str(model_dir), device=args.device)

    print(f"Model: {model_dir}")
    print(f"Device: {translator.device}  Compute type: {translator.compute_type}")

    if args.text:
        print(
            translate(
                translator,
                sp_source,
                sp_target,
                args.text,
                beam_size=args.beam_size,
                max_decoding_length=args.max_decoding_length,
            )
        )
        return

    while True:
        try:
            line = input("EN> ").strip()
        except EOFError:
            break

        if not line or line.lower() in {"q", "quit", "exit"}:
            break

        zh = translate(
            translator,
            sp_source,
            sp_target,
            line,
            beam_size=args.beam_size,
            max_decoding_length=args.max_decoding_length,
        )
        print(f"ZH> {zh}")


if __name__ == "__main__":
    main()

