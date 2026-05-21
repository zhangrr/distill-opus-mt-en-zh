import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
import torch.nn.functional as F
from datasets import DatasetDict, load_dataset, load_from_disk
from datasets import concatenate_datasets
from transformers import (
    DataCollatorForSeq2Seq,
    MarianConfig,
    MarianMTModel,
    MarianTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrainerCallback,
)


class DistillSeq2SeqTrainer(Seq2SeqTrainer):
    def __init__(
        self,
        *args: Any,
        teacher_model: MarianMTModel,
        temperature: float = 2.0,
        alpha_ce: float = 0.5,
        teacher_dtype: str = "fp16",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.temperature = temperature
        self.alpha_ce = alpha_ce
        self.teacher_dtype = teacher_dtype
        self._teacher_prepared = False

    def _prepare_teacher(self, student_model: torch.nn.Module) -> None:
        if self._teacher_prepared:
            return

        device = next(student_model.parameters()).device
        self.teacher_model.to(device)
        self.teacher_model.eval()
        self.teacher_model.requires_grad_(False)

        if self.teacher_dtype == "fp16":
            self.teacher_model.half()
        elif self.teacher_dtype == "bf16":
            self.teacher_model.to(dtype=torch.bfloat16)
        elif self.teacher_dtype == "fp32":
            self.teacher_model.float()
        else:
            raise ValueError(f"Unknown teacher_dtype: {self.teacher_dtype}")

        self._teacher_prepared = True

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # type: ignore[override]
        labels = inputs.get("labels")
        outputs_student = model(**inputs)
        loss_ce = outputs_student.loss

        if self.alpha_ce >= 1.0:
            return (loss_ce, outputs_student) if return_outputs else loss_ce

        self._prepare_teacher(model)

        input_ids = inputs["input_ids"]
        attention_mask = inputs.get("attention_mask")
        decoder_input_ids = inputs.get("decoder_input_ids")

        with torch.no_grad():
            outputs_teacher = self.teacher_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
            )

        t = self.temperature
        student_log_probs = F.log_softmax(outputs_student.logits.float() / t, dim=-1)
        teacher_probs = F.softmax(outputs_teacher.logits.float() / t, dim=-1)

        if labels is not None:
            mask = labels.ne(-100)
            student_log_probs = student_log_probs[mask]
            teacher_probs = teacher_probs[mask]

        loss_kd = F.kl_div(student_log_probs, teacher_probs, reduction="batchmean") * (
            t * t
        )
        loss = self.alpha_ce * loss_ce + (1.0 - self.alpha_ce) * loss_kd
        return (loss, outputs_student) if return_outputs else loss


class ZeroPadEmbeddingCallback(TrainerCallback):
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = pad_token_id

    def _zero_pad(self, model: torch.nn.Module | None) -> None:
        if model is None:
            return
        if not hasattr(model, "get_input_embeddings"):
            return
        embeddings = model.get_input_embeddings()
        if embeddings is None or not hasattr(embeddings, "weight"):
            return
        weight = embeddings.weight
        if self.pad_token_id < 0 or self.pad_token_id >= weight.shape[0]:
            return
        with torch.no_grad():
            weight[self.pad_token_id].zero_()

    def on_train_begin(self, args, state, control, **kwargs):  # type: ignore[override]
        self._zero_pad(kwargs.get("model"))

    def on_step_end(self, args, state, control, **kwargs):  # type: ignore[override]
        self._zero_pad(kwargs.get("model"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distill a tiny en->zh Marian model.")
    parser.add_argument(
        "--teacher-model",
        default="Helsinki-NLP/opus-mt-en-zh",
        help="Teacher model name or path.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default="",
        help="Optional tokenizer name or path. Defaults to --teacher-model.",
    )
    parser.add_argument(
        "--student-model",
        default="",
        help="Optional path to an existing student model directory (loads weights instead of random init).",
    )
    parser.add_argument(
        "--student-config",
        default="student_config.json",
        help="Path to student MarianConfig JSON.",
    )
    parser.add_argument(
        "--init-from-teacher",
        action="store_true",
        help="Initialize the student weights from the teacher (requires matching d_model/heads/ffn_dim).",
    )
    parser.add_argument(
        "--init-from-teacher-decoder-layer-map",
        default="",
        help="Optional comma-separated teacher decoder layer indices to copy into student layers "
        "(e.g. '0,5' for a 2-layer student).",
    )

    parser.add_argument(
        "--dataset",
        default="",
        help="Optional Hugging Face dataset name (e.g. opus100). Ignored if --dataset-disk-path is set.",
    )
    parser.add_argument(
        "--dataset-disk-path",
        default="",
        help="Optional path to a local Hugging Face DatasetDict saved via save_to_disk().",
    )
    parser.add_argument(
        "--dataset-config",
        default="",
        help="Optional Hugging Face dataset config name (e.g. en-zh). Ignored if --dataset-disk-path is set.",
    )
    parser.add_argument("--dataset-train-split", default="train")
    parser.add_argument("--dataset-eval-split", default="validation")
    parser.add_argument(
        "--translation-column",
        default="translation",
        help="Column that contains a dict of translations (default: translation).",
    )
    parser.add_argument("--source-lang", default="en")
    parser.add_argument("--target-lang", default="zh")

    parser.add_argument("--train-csv", default="data/train.eng-zho.csv")
    parser.add_argument("--eval-csv", default="data/eval.eng-zho.csv")
    parser.add_argument(
        "--extra-train-csv",
        action="append",
        default=[],
        help="Optional CSV (columns: source,target) to append to the training split. Can be passed multiple times.",
    )
    parser.add_argument(
        "--extra-train-repeat",
        type=int,
        default=1,
        help="Repeat the --extra-train-csv dataset N times for oversampling (default: 1).",
    )
    parser.add_argument("--output-dir", default="outputs/opus-mt-tiny-eng-zho")

    parser.add_argument("--max-source-length", type=int, default=128)
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument(
        "--preprocess-num-proc",
        type=int,
        default=0,
        help="Number of processes for dataset.map preprocessing (0 disables).",
    )

    parser.add_argument("--num-train-epochs", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--per-device-eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)

    parser.add_argument("--eval-steps", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument(
        "--resume-from-checkpoint",
        default="",
        help="Path to a Trainer checkpoint directory to resume from.",
    )

    parser.add_argument("--fp16", action="store_true", help="Enable fp16 training.")
    parser.add_argument("--bf16", action="store_true", help="Enable bf16 training.")
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for the student.",
    )

    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--alpha-ce", type=float, default=0.5)
    parser.add_argument(
        "--teacher-dtype",
        choices=["fp16", "bf16", "fp32"],
        default="fp16",
        help="Teacher dtype on GPU (fp16 saves memory).",
    )

    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer_source = args.tokenizer_dir or args.teacher_model
    tokenizer = MarianTokenizer.from_pretrained(tokenizer_source)

    teacher = MarianMTModel.from_pretrained(args.teacher_model)

    if args.student_model:
        if args.init_from_teacher:
            raise ValueError("Use either --student-model or --init-from-teacher, not both.")
        student = MarianMTModel.from_pretrained(args.student_model)
        if student.config.vocab_size != len(tokenizer):
            raise ValueError(
                f"Student vocab_size ({student.config.vocab_size}) != tokenizer size ({len(tokenizer)}). "
                "For KD, vocab must match teacher/tokenizer."
            )
    else:
        student_config = MarianConfig.from_json_file(args.student_config)
        if student_config.vocab_size != len(tokenizer):
            raise ValueError(
                f"Student vocab_size ({student_config.vocab_size}) != tokenizer size ({len(tokenizer)}). "
                "For KD, vocab must match teacher/tokenizer."
            )
        student = MarianMTModel(student_config)
    # Keep the pad embedding as a zero vector to align with Marian/CT2 behavior
    # (CT2 removes <pad> and starts the decoder from a zero embedding).
    pad_id = student.config.pad_token_id
    if pad_id is not None:
        with torch.no_grad():
            student.get_input_embeddings().weight[pad_id].zero_()
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable()

    if args.init_from_teacher:
        required_equalities = [
            ("d_model", student.config.d_model, teacher.config.d_model),
            (
                "encoder_attention_heads",
                student.config.encoder_attention_heads,
                teacher.config.encoder_attention_heads,
            ),
            (
                "decoder_attention_heads",
                student.config.decoder_attention_heads,
                teacher.config.decoder_attention_heads,
            ),
            ("encoder_ffn_dim", student.config.encoder_ffn_dim, teacher.config.encoder_ffn_dim),
            ("decoder_ffn_dim", student.config.decoder_ffn_dim, teacher.config.decoder_ffn_dim),
        ]
        mismatched = [(name, s, t) for name, s, t in required_equalities if s != t]
        if mismatched:
            mismatch_str = ", ".join(f"{n}={s}!={t}" for n, s, t in mismatched)
            raise ValueError(
                "Cannot --init-from-teacher due to config mismatch: " + mismatch_str
            )

        decoder_map: list[int] | None = None
        if args.init_from_teacher_decoder_layer_map:
            decoder_map = [
                int(x.strip())
                for x in args.init_from_teacher_decoder_layer_map.split(",")
                if x.strip()
            ]
            if len(decoder_map) != student.config.decoder_layers:
                raise ValueError(
                    "--init-from-teacher-decoder-layer-map must have "
                    f"{student.config.decoder_layers} entries; got {len(decoder_map)}."
                )

        teacher_sd = teacher.state_dict()
        student_sd = student.state_dict()
        merged_sd = dict(student_sd)

        copied_exact = 0
        skipped_shape = 0
        for k, v in teacher_sd.items():
            if k in student_sd and student_sd[k].shape == v.shape:
                merged_sd[k] = v
                copied_exact += 1
            elif k in student_sd:
                skipped_shape += 1

        copied_mapped = 0
        if decoder_map is not None:
            for student_idx, teacher_idx in enumerate(decoder_map):
                prefix_teacher = f"model.decoder.layers.{teacher_idx}."
                prefix_student = f"model.decoder.layers.{student_idx}."
                for k, v in teacher_sd.items():
                    if not k.startswith(prefix_teacher):
                        continue
                    new_k = prefix_student + k[len(prefix_teacher) :]
                    if new_k in student_sd and student_sd[new_k].shape == v.shape:
                        merged_sd[new_k] = v
                        copied_mapped += 1

        load_result = student.load_state_dict(merged_sd, strict=False)
        print(
            "Initialized student from teacher weights:",
            {
                "copied_exact": copied_exact,
                "copied_mapped": copied_mapped,
                "skipped_shape_mismatch": skipped_shape,
                "missing_keys": len(load_result.missing_keys),
                "unexpected_keys": len(load_result.unexpected_keys),
            },
        )

    if args.dataset_disk_path:
        base = load_from_disk(args.dataset_disk_path)
        if not isinstance(base, DatasetDict):
            raise TypeError(
                "--dataset-disk-path must point to a DatasetDict with named splits "
                f"(got {type(base).__name__})."
            )
    elif args.dataset:
        ds_name = args.dataset_config if args.dataset_config else None
        base = load_dataset(args.dataset, ds_name)
    else:
        base = None

    if base is not None:
        if args.dataset_train_split not in base:
            raise ValueError(
                "Dataset missing split "
                f"{args.dataset_train_split}; found: {list(base.keys())}"
            )
        if args.dataset_eval_split not in base:
            raise ValueError(
                "Dataset missing split "
                f"{args.dataset_eval_split}; found: {list(base.keys())}"
            )

        train_base = base[args.dataset_train_split]
        eval_base = base[args.dataset_eval_split]

        def to_pairs(batch: dict) -> dict:
            translations = batch[args.translation_column]
            sources: list[str] = []
            targets: list[str] = []
            for t in translations:
                if not isinstance(t, dict):
                    sources.append("")
                    targets.append("")
                    continue
                sources.append(t.get(args.source_lang, ""))
                targets.append(t.get(args.target_lang, ""))
            return {"source": sources, "target": targets}

        train_pairs = train_base.map(
            to_pairs,
            batched=True,
            remove_columns=train_base.column_names,
            desc="Extracting translation pairs (train)",
        )
        eval_pairs = eval_base.map(
            to_pairs,
            batched=True,
            remove_columns=eval_base.column_names,
            desc="Extracting translation pairs (eval)",
        )

        raw = DatasetDict({"train": train_pairs, "validation": eval_pairs})
    else:
        raw = load_dataset(
            "csv",
            data_files={"train": args.train_csv, "validation": args.eval_csv},
        )

    if args.max_train_samples and args.max_train_samples > 0:
        raw["train"] = raw["train"].select(range(min(args.max_train_samples, len(raw["train"]))))
    if args.max_eval_samples and args.max_eval_samples > 0:
        raw["validation"] = raw["validation"].select(
            range(min(args.max_eval_samples, len(raw["validation"])))
        )

    if args.extra_train_csv:
        required_columns = {"source", "target"}
        extras = []
        for csv_path in args.extra_train_csv:
            extra = load_dataset("csv", data_files={"train": csv_path})["train"]
            if not required_columns.issubset(set(extra.column_names)):
                raise ValueError(
                    f"--extra-train-csv must contain columns {sorted(required_columns)}; found: {extra.column_names}"
                )
            repeat = max(1, args.extra_train_repeat)
            if repeat > 1:
                extra = concatenate_datasets([extra] * repeat)
            extras.append(extra)
        raw["train"] = concatenate_datasets([raw["train"], *extras])

    def preprocess(batch: dict) -> dict:
        model_inputs = tokenizer(
            batch["source"],
            max_length=args.max_source_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target"],
            max_length=args.max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    tokenized = raw.map(
        preprocess,
        batched=True,
        remove_columns=raw["train"].column_names,
        desc="Tokenizing",
        num_proc=args.preprocess_num_proc if args.preprocess_num_proc > 0 else None,
    )

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=student)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        bleu = sacrebleu.corpus_bleu(decoded_preds, [decoded_labels]).score
        return {"bleu": bleu}

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.num_train_epochs,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=args.fp16,
        bf16=args.bf16,
        logging_steps=args.logging_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        report_to=[],
        predict_with_generate=True,
        generation_num_beams=args.num_beams,
        generation_max_length=args.max_target_length,
        seed=args.seed,
    )

    trainer = DistillSeq2SeqTrainer(
        model=student,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=data_collator,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[ZeroPadEmbeddingCallback(pad_token_id=tokenizer.pad_token_id)],
        teacher_model=teacher,
        temperature=args.temperature,
        alpha_ce=args.alpha_ce,
        teacher_dtype=args.teacher_dtype,
    )

    output_dir.joinpath("run_args.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint or None)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))


if __name__ == "__main__":
    main()
