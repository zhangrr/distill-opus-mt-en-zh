import argparse
import json
from pathlib import Path

from transformers import MarianConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a smaller Marian config for en->zh distillation."
    )
    parser.add_argument(
        "--teacher-model",
        default="Helsinki-NLP/opus-mt-en-zh",
        help="Teacher model name (used as a base config).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("student_config.json"),
        help="Where to write the student config JSON.",
    )
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--encoder-layers", type=int, default=6)
    parser.add_argument("--decoder-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=8)
    parser.add_argument("--ffn-dim", type=int, default=1536)
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=0,
        help="Optional vocab size override. If set (>0), updates vocab_size/decoder_vocab_size and sets "
        "pad_token_id/decoder_start_token_id to vocab_size-1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    teacher = MarianConfig.from_pretrained(args.teacher_model)
    student_dict = teacher.to_dict()

    student_dict.update(
        {
            "d_model": args.d_model,
            "encoder_layers": args.encoder_layers,
            "decoder_layers": args.decoder_layers,
            "encoder_attention_heads": args.attention_heads,
            "decoder_attention_heads": args.attention_heads,
            "encoder_ffn_dim": args.ffn_dim,
            "decoder_ffn_dim": args.ffn_dim,
        }
    )

    if args.vocab_size and args.vocab_size > 0:
        student_dict["vocab_size"] = args.vocab_size
        student_dict["decoder_vocab_size"] = args.vocab_size
        pad_id = args.vocab_size - 1
        student_dict["pad_token_id"] = pad_id
        student_dict["decoder_start_token_id"] = pad_id

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(student_dict, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Wrote: {args.output}")
    print(
        "Student summary:",
        {
            "vocab_size": student_dict["vocab_size"],
            "pad_token_id": student_dict["pad_token_id"],
            "d_model": student_dict["d_model"],
            "encoder_layers": student_dict["encoder_layers"],
            "decoder_layers": student_dict["decoder_layers"],
            "ffn_dim": student_dict["encoder_ffn_dim"],
            "heads": student_dict["encoder_attention_heads"],
        },
    )


if __name__ == "__main__":
    main()
