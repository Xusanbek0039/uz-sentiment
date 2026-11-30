"""Transformer modelni HF Trainer bilan fine-tune qilish (og'irlikli cross-entropy).

Ishga tushirish:
    python -m uz_sentiment.transformer.train --model tahrirchi/tahrirchi-bert-base \\
        --weighting sqrt --epochs 3
    python -m uz_sentiment.transformer.train --subset 2000 --epochs 1   # smoke test
"""

import argparse
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from uz_sentiment.baseline import load_split
from uz_sentiment.config import (
    LABEL_COLUMN,
    LABELS,
    TEXT_COLUMN,
    TOKEN_LENGTHS_PATH,
    TRANSFORMER_EXPERIMENTS_PATH,
)
from uz_sentiment.evaluate import compute_metrics, save_metrics
from uz_sentiment.transformer.config import (
    LOGGING_STEPS,
    MAX_EXPECTED_HOURS,
    TIME_ESTIMATE_STEP,
    WEIGHTING_SCHEMES,
    TrainConfig,
)
from uz_sentiment.transformer.data import (
    ID2LABEL,
    LABEL2ID,
    casing_report,
    choose_max_length,
    length_stats,
    save_token_report,
    subset_splits,
    to_dataset,
    token_lengths,
)
from uz_sentiment.transformer.weights import compute_class_weights

CHECKPOINTS_DIRNAME: str = "checkpoints"
EXIT_TOO_SLOW: int = 2


# ---------------------------------------------------------------- yordamchilar


def set_all_seeds(seed: int) -> None:
    """random, numpy, torch va transformers uchun bir xil seed."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Qatorlar bo'yicha barqaror softmax."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def metrics_from_logits(logits: np.ndarray, label_ids: np.ndarray) -> dict[str, Any]:
    """Logitlardan `evaluate.compute_metrics` natijasi (ehtimolliklar LABELS tartibida)."""
    proba = softmax(np.asarray(logits, dtype="float64"))
    y_true = [ID2LABEL[int(i)] for i in label_ids]
    y_pred = [ID2LABEL[int(i)] for i in proba.argmax(axis=1)]
    return compute_metrics(y_true, y_pred, proba)


def flatten_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Trainer uchun tekis lug'at: macro_f1, accuracy, f1_<sinf> ..."""
    flat = {key: value for key, value in metrics.items() if isinstance(value, float)}
    for label in LABELS:
        flat[f"f1_{label}"] = metrics["per_class"][label]["f1"]
    return flat


def trainer_metrics(eval_pred: Any) -> dict[str, float]:
    """Trainer'ning compute_metrics funksiyasi."""
    logits, label_ids = eval_pred
    return flatten_metrics(metrics_from_logits(logits, label_ids))


def gpu_info() -> dict[str, Any]:
    """GPU nomi va o'qitish davomidagi maksimal xotira (MB)."""
    if not torch.cuda.is_available():
        return {"device": "cpu", "gpu_name": None, "max_gpu_memory_mb": None}
    return {
        "device": "cuda",
        "gpu_name": torch.cuda.get_device_name(0),
        "max_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }


def directory_size_mb(path: Path) -> float:
    """Papkadagi barcha fayllar hajmi (MB)."""
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file()) / 1024**2


# ---------------------------------------------------------------- Trainer qismlari


class WeightedTrainer(Trainer):
    """Sinf og'irlikli CrossEntropyLoss bilan Trainer."""

    def __init__(self, *args: Any, class_weights: torch.Tensor, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """Og'irlikli loss: og'irliklar logitlar turgan qurilmaga ko'chiriladi."""
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(logits.float(), labels)
        return (loss, outputs) if return_outputs else loss


class TimeBudgetCallback(TrainerCallback):
    """Birinchi qadamlar tezligidan umumiy vaqtni baholaydi, limitdan oshsa to'xtatadi."""

    def __init__(self, eval_overhead: float, limit_hours: float | None) -> None:
        self.eval_overhead = eval_overhead
        self.limit_hours = limit_hours
        self.start: float | None = None
        self.seconds_per_step: float | None = None
        self.estimated_hours: float | None = None
        self.stopped = False

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.start = time.perf_counter()

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step != min(TIME_ESTIMATE_STEP, state.max_steps) or self.start is None:
            return
        self.seconds_per_step = (time.perf_counter() - self.start) / state.global_step
        total = self.seconds_per_step * state.max_steps * (1 + self.eval_overhead)
        self.estimated_hours = total / 3600
        print(
            f"[vaqt] {state.global_step} qadam: {self.seconds_per_step:.3f} s/qadam, "
            f"jami {state.max_steps} qadam, taxminiy vaqt {self.estimated_hours:.2f} soat",
            flush=True,
        )
        if self.limit_hours is not None and self.estimated_hours > self.limit_hours:
            print(
                f"[vaqt] Taxminiy vaqt {self.limit_hours} soatdan ko'p, o'qitish to'xtatildi. "
                "Davom ettirish uchun --allow-long bering.",
                flush=True,
            )
            self.stopped = True
            control.should_training_stop = True


def training_arguments(config: TrainConfig, checkpoints: Path) -> TrainingArguments:
    """Trainer argumentlari: har epoch oxirida baholash va saqlash, eng yaxshisini yuklash."""
    return TrainingArguments(
        output_dir=str(checkpoints),
        per_device_train_batch_size=config.batch_size,
        per_device_eval_batch_size=config.batch_size * 2,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        learning_rate=config.lr,
        num_train_epochs=config.epochs,
        # transformers 5.x: [0, 1) oralig'idagi float umumiy qadamlarning ulushi sifatida olinadi
        warmup_steps=config.warmup_ratio,
        weight_decay=config.weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=LOGGING_STEPS,
        logging_first_step=True,
        report_to="none",
        disable_tqdm=True,
        fp16=config.resolved_fp16(),
        seed=config.seed,
        data_seed=config.seed,
        dataloader_num_workers=0,
        # O'xshash uzunlikdagi matnlar bitta batch'da: padding va vaqt kamayadi
        train_sampling_strategy="group_by_length" if config.group_by_length else "random",
    )


# ---------------------------------------------------------------- tayyorlash


def prepare_max_length(
    config: TrainConfig, tokenizer: Any, train_texts: pd.Series
) -> tuple[int, dict[str, Any]]:
    """Token uzunligini o'lchaydi, max_length tanlaydi va hisobotni saqlaydi."""
    lengths = token_lengths(tokenizer, train_texts.tolist())
    stats = length_stats(lengths)
    chosen = choose_max_length(stats)
    max_length = config.max_length or chosen
    report = {
        "train_texts": len(train_texts),
        "token_lengths": stats,
        "chosen_max_length": chosen,
        "used_max_length": max_length,
        "truncated_share": float((lengths > max_length).mean()),
        "casing": casing_report(tokenizer),
    }
    if config.subset is None:
        save_token_report(config.model_name, report, TOKEN_LENGTHS_PATH)
    return max_length, report


def load_data(config: TrainConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train va val bo'linmalarini o'qiydi (--subset bo'lsa kichraytiradi)."""
    return subset_splits(load_split("train"), load_split("val"), config.subset, config.seed)


def build_model(config: TrainConfig) -> Any:
    """Tasniflash boshi bilan model, label xaritasi LABELS tartibida."""
    model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    if config.freeze_embeddings:
        freeze_word_embeddings(model)
    return model


def freeze_word_embeddings(model: Any) -> None:
    """So'z embedding jadvalini muzlatadi: gradient va optimizer holati unga ajratilmaydi."""
    model.get_input_embeddings().weight.requires_grad_(False)


def trainable_parameters(model: Any) -> int:
    """O'qitiladigan parametrlar soni."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- natijalarni saqlash


def experiment_row(
    config: TrainConfig, val_metrics: dict[str, Any], summary: dict[str, Any]
) -> dict[str, Any]:
    """reports/transformer/experiments.csv uchun bitta qator."""
    per_class = val_metrics["per_class"]
    return {
        "id": config.experiment_id or config.run_id,
        "run_id": config.run_id,
        "model": config.model_name,
        "weighting": config.class_weighting,
        "params": json.dumps(
            {
                "lr": config.lr,
                "batch_size": config.batch_size,
                "epochs": config.epochs,
                "max_length": summary["max_length"],
                "warmup_ratio": config.warmup_ratio,
                "weight_decay": config.weight_decay,
                "subset": config.subset,
            }
        ),
        "val_macro_f1": val_metrics["macro_f1"],
        "val_accuracy": val_metrics["accuracy"],
        **{f"val_f1_{label}": per_class[label]["f1"] for label in LABELS},
        "epochs_run": summary["epochs_run"],
        "best_epoch": summary["best_epoch"],
        "train_minutes": round(summary["train_seconds"] / 60, 1),
        "seconds_per_step": summary["seconds_per_step"],
        "size_mb": summary["size_mb"],
        "parameters_m": round(summary["parameters"] / 1e6, 1),
        "trainable_m": round(summary["trainable_parameters"] / 1e6, 1),
        "gpu_name": summary["gpu_name"],
        "max_gpu_memory_mb": summary["max_gpu_memory_mb"],
        "note": summary.get("note", ""),
    }


def append_experiment(row: dict[str, Any], path: Path = TRANSFORMER_EXPERIMENTS_PATH) -> None:
    """Qatorni CSV'ga qo'shadi, shu run_id li eski qator almashtiriladi."""
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not table.empty:
        table = table[table["run_id"] != row["run_id"]]
    table = pd.concat([table, pd.DataFrame([row])], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def save_run(
    trainer: Trainer, tokenizer: Any, config: TrainConfig, summary: dict, val_metrics: dict
) -> None:
    """Eng yaxshi model, tokenizer, sozlama va metrikalarni saqlaydi, checkpointlarni o'chiradi."""
    run_dir = config.run_dir
    trainer.save_model(str(run_dir))
    tokenizer.save_pretrained(str(run_dir))
    shutil.rmtree(run_dir / CHECKPOINTS_DIRNAME, ignore_errors=True)
    train_config = {
        **config.to_dict(),
        "max_length": summary["max_length"],
        "fp16": config.resolved_fp16(),
    }
    (run_dir / "train_config.json").write_text(
        json.dumps(train_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary["size_mb"] = round(directory_size_mb(run_dir), 1)
    save_metrics({"val": val_metrics, **summary}, run_dir / "metrics.json")


# ---------------------------------------------------------------- asosiy oqim


def train(config: TrainConfig, limit_hours: float | None = MAX_EXPECTED_HOURS) -> dict[str, Any]:
    """Bitta tajribani to'liq bajaradi va qisqa natijani qaytaradi."""
    set_all_seeds(config.seed)
    train_df, val_df = load_data(config)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    max_length, token_report = prepare_max_length(config, tokenizer, train_df[TEXT_COLUMN])
    print(f"max_length={max_length}, token uzunligi: {token_report['token_lengths']}", flush=True)
    print(f"Katta/kichik harf: {json.dumps(token_report['casing'], ensure_ascii=False)}")
    train_ds = to_dataset(train_df, tokenizer, max_length)
    val_ds = to_dataset(val_df, tokenizer, max_length)
    weights = compute_class_weights(train_df[LABEL_COLUMN].tolist(), config.class_weighting)
    print(f"Sinf og'irliklari ({config.class_weighting}): {weights.tolist()}", flush=True)

    model = build_model(config)
    budget = TimeBudgetCallback(len(val_ds) / len(train_ds) / 3, limit_hours)
    trainer = WeightedTrainer(
        model=model,
        args=training_arguments(config, config.run_dir / CHECKPOINTS_DIRNAME),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=trainer_metrics,
        callbacks=[EarlyStoppingCallback(config.early_stopping_patience), budget],
        class_weights=weights,
    )
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    train_seconds = time.perf_counter() - start
    if budget.stopped:
        shutil.rmtree(config.run_dir, ignore_errors=True)
        return {"stopped": True, "estimated_hours": budget.estimated_hours}

    prediction = trainer.predict(val_ds)
    val_metrics = metrics_from_logits(prediction.predictions, prediction.label_ids)
    summary = {
        "run_id": config.run_id,
        "max_length": max_length,
        "train_seconds": round(train_seconds, 1),
        "seconds_per_step": budget.seconds_per_step,
        "epochs_run": float(trainer.state.epoch or 0),
        "best_epoch": _best_epoch(trainer),
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": trainable_parameters(model),
        "train_size": len(train_df),
        "val_size": len(val_df),
        **gpu_info(),
    }
    save_run(trainer, tokenizer, config, summary, val_metrics)
    if config.subset is None:
        append_experiment(experiment_row(config, val_metrics, summary))
    return {"stopped": False, "val": val_metrics, **summary}


def _best_epoch(trainer: Trainer) -> float | None:
    """Eng yaxshi macro_f1 qayd etilgan epoch."""
    evals = [log for log in trainer.state.log_history if "eval_macro_f1" in log]
    if not evals:
        return None
    return float(max(evals, key=lambda log: log["eval_macro_f1"])["epoch"])


# ---------------------------------------------------------------- CLI


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Transformer modelni fine-tune qiladi.")
    parser.add_argument("--model", default=defaults.model_name, help="HF Hub ID yoki papka")
    parser.add_argument("--weighting", choices=WEIGHTING_SCHEMES, default="balanced")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--grad-accum", type=int, default=defaults.gradient_accumulation_steps)
    parser.add_argument("--max-length", type=int, default=None, help="Berilmasa o'lchab tanlanadi")
    parser.add_argument("--subset", type=int, default=None, help="Smoke test uchun train hajmi")
    parser.add_argument("--patience", type=int, default=defaults.early_stopping_patience)
    parser.add_argument("--experiment-id", default=None, help="Masalan T1")
    parser.add_argument(
        "--freeze-embeddings",
        action="store_true",
        help="So'z embedding jadvalini o'qitmaslik (kichik GPU xotirasi uchun)",
    )
    parser.add_argument(
        "--fp16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Berilmasa avtomatik: CUDA bor va GPU tez fp16'ni qo'llasa yoqiladi",
    )
    parser.add_argument("--output-dir", type=Path, default=defaults.output_dir)
    parser.add_argument(
        "--allow-long",
        action="store_true",
        help=f"Taxminiy vaqt {MAX_EXPECTED_HOURS} soatdan oshsa ham davom etish",
    )
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> TrainConfig:
    """CLI argumentlaridan TrainConfig yaratadi."""
    return TrainConfig(
        model_name=args.model,
        max_length=args.max_length,
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        class_weighting=args.weighting,
        output_dir=args.output_dir,
        subset=args.subset,
        gradient_accumulation_steps=args.grad_accum,
        early_stopping_patience=args.patience,
        experiment_id=args.experiment_id,
        fp16=args.fp16,
        freeze_embeddings=args.freeze_embeddings,
    )


def main(argv: list[str] | None = None) -> int:
    """O'qitishni ishga tushiradi va natijani chiqaradi."""
    args = parse_args(argv)
    try:
        config = config_from_args(args)
        result = train(config, None if args.allow_long else MAX_EXPECTED_HOURS)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    if result["stopped"]:
        print(f"To'xtatildi: taxminiy vaqt {result['estimated_hours']:.2f} soat.")
        return EXIT_TOO_SLOW
    val = result["val"]
    print(
        f"\n{config.run_id}: val macro-F1 {val['macro_f1']:.4f}, accuracy {val['accuracy']:.4f}, "
        f"vaqt {result['train_seconds'] / 60:.1f} daqiqa, saqlandi: {config.run_dir}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
