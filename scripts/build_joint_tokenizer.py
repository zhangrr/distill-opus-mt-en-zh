import argparse
import json
import random
from pathlib import Path

import sentencepiece as spm
from datasets import DatasetDict, load_dataset, load_from_disk


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a joint (en+zh) SentencePiece tokenizer for a tiny Marian model."
    )
    parser.add_argument(
        "--dataset",
        default="opus100",
        help="Hugging Face dataset name (default: opus100). Ignored if --dataset-disk-path is set.",
    )
    parser.add_argument(
        "--dataset-disk-path",
        default="",
        help="Optional path to a local Hugging Face DatasetDict saved via save_to_disk().",
    )
    parser.add_argument(
        "--dataset-config",
        default="en-zh",
        help="Dataset config (default: en-zh). Ignored if --dataset-disk-path is set.",
    )
    parser.add_argument("--dataset-train-split", default="train")
    parser.add_argument(
        "--translation-column",
        default="translation",
        help="Column that contains a dict of translations (default: translation).",
    )
    parser.add_argument("--source-lang", default="en")
    parser.add_argument("--target-lang", default="zh")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=200_000,
        help="Max dataset samples to use for tokenizer training (0 = full split).",
    )
    parser.add_argument(
        "--extra-csv",
        action="append",
        default=[],
        help="Optional CSV (columns: source,target) to include in tokenizer training. Can be passed multiple times.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=32_000,
        help="SentencePiece vocab size (pad token is added separately).",
    )
    parser.add_argument(
        "--model-type",
        choices=["unigram", "bpe"],
        default="unigram",
        help="SentencePiece model type.",
    )
    parser.add_argument(
        "--character-coverage",
        type=float,
        default=0.9995,
        help="Character coverage for SentencePiece (use ~0.9995 for Chinese).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tokenizers/opus100_joint32k"),
        help="Output directory for the tokenizer files (source.spm/target.spm/vocab.json).",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _read_extra_csv(path: Path) -> list[tuple[str, str]]:
    import csv

    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            s = (r.get("source") or "").strip()
            t = (r.get("target") or "").strip()
            if not s or not t:
                continue
            rows.append((s, t))
    return rows


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.joint.txt"

    if args.dataset_disk_path:
        base = load_from_disk(args.dataset_disk_path)
        if not isinstance(base, DatasetDict):
            raise TypeError(
                "--dataset-disk-path must point to a DatasetDict with named splits "
                f"(got {type(base).__name__})."
            )
        if args.dataset_train_split not in base:
            raise ValueError(
                f"Dataset missing split {args.dataset_train_split}; found: {list(base.keys())}"
            )
        ds = base[args.dataset_train_split]
    else:
        ds = load_dataset(args.dataset, args.dataset_config, split=args.dataset_train_split)
    if args.max_samples and args.max_samples > 0:
        ds = ds.select(range(min(args.max_samples, len(ds))))

    extra_pairs: list[tuple[str, str]] = []
    for csv_path in args.extra_csv:
        extra_pairs.extend(_read_extra_csv(Path(csv_path)))

    with corpus_path.open("w", encoding="utf-8") as f:
        for ex in ds:
            tr = ex.get(args.translation_column) or {}
            if not isinstance(tr, dict):
                continue
            src = (tr.get(args.source_lang) or "").strip()
            tgt = (tr.get(args.target_lang) or "").strip()
            if src:
                f.write(src.replace("\n", " ").strip() + "\n")
            if tgt:
                f.write(tgt.replace("\n", " ").strip() + "\n")
        for src, tgt in extra_pairs:
            f.write(src.replace("\n", " ").strip() + "\n")
            f.write(tgt.replace("\n", " ").strip() + "\n")

    prefix = str(out_dir / "spm")
    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=prefix,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=args.character_coverage,
        # Match Marian special ids: eos=0, unk=1, no bos.
        eos_id=0,
        unk_id=1,
        bos_id=-1,
        pad_id=-1,
        shuffle_input_sentence=True,
    )

    model_path = out_dir / "spm.model"
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    (out_dir / "source.spm").write_bytes(model_path.read_bytes())
    (out_dir / "target.spm").write_bytes(model_path.read_bytes())

    processor = spm.SentencePieceProcessor(model_file=str(model_path))
    pieces = [processor.id_to_piece(i) for i in range(processor.get_piece_size())]
    if not pieces or pieces[0] != "</s>" or pieces[1] != "<unk>":
        raise ValueError(
            "Unexpected special token ids in the trained SentencePiece model. "
            f"First pieces: {pieces[:4]}"
        )

    vocab: dict[str, int] = {p: i for i, p in enumerate(pieces)}
    pad_id = len(vocab)
    vocab["<pad>"] = pad_id

    (out_dir / "vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (out_dir / "tokenizer_config.json").write_text(
        json.dumps({"model_max_length": 512}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Wrote tokenizer:", out_dir)
    print(
        "Summary:",
        {
            "spm_vocab_size": processor.get_piece_size(),
            "total_vocab_size": len(vocab),
            "pad_token_id": pad_id,
            "corpus_lines": sum(1 for _ in corpus_path.open("r", encoding="utf-8")),
            "extra_pairs": len(extra_pairs),
        },
    )


if __name__ == "__main__":
    main()
