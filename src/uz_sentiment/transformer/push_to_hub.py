"""O'qitilgan transformer modelni HF model card bilan HuggingFace Hub'ga yuklash.

Ishga tushirish (token HF_TOKEN muhit o'zgaruvchisidan olinadi):
    python -m uz_sentiment.transformer.push_to_hub models/transformer/<run_id> \\
        Xusanbek0039/uz-sentiment-tahrirchi
    python -m uz_sentiment.transformer.push_to_hub models/transformer/<run_id> <repo> --card-only
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from uz_sentiment.config import BASELINE_REPORTS_DIR, HF_DATASET_ID, LABELS, TRANSFORMER_REPORTS_DIR

TOKEN_ENV: str = "HF_TOKEN"
MODEL_CARD_FILENAME: str = "README.md"
DEFAULT_LICENSE: str = "mit"
GITHUB_URL: str = "https://github.com/Xusanbek0039/uz-sentiment"


def get_token() -> str:
    """HF_TOKEN muhit o'zgaruvchisidan tokenni oladi."""
    token = os.environ.get(TOKEN_ENV, "").strip()
    if not token:
        raise RuntimeError(
            f"{TOKEN_ENV} muhit o'zgaruvchisi topilmadi. Tokenni "
            "https://huggingface.co/settings/tokens dan oling (write huquqi bilan) va o'rnating: "
            f'PowerShell: $env:{TOKEN_ENV}="hf_..." | bash: export {TOKEN_ENV}=hf_...'
        )
    return token


def _read_json(path: Path) -> dict[str, Any] | None:
    """JSON faylni o'qiydi, bo'lmasa None."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _metrics_row(name: str, metrics: dict[str, Any] | None) -> str:
    """Model card jadvali uchun bitta qator."""
    if metrics is None:
        return f"| {name} | - | - | - | - | - |"
    f1 = [f"{metrics['per_class'][label]['f1']:.3f}" for label in LABELS]
    return (
        f"| {name} | {metrics['macro_f1']:.3f} | {metrics['accuracy']:.3f} | "
        + " | ".join(f1)
        + " |"
    )


def _front_matter(base_model: str, license_id: str) -> list[str]:
    """HF model card YAML metadata."""
    return [
        "---",
        "language: uz",
        f"license: {license_id}",
        "datasets:",
        f"- {HF_DATASET_ID}",
        "metrics:",
        "- f1",
        "- accuracy",
        f"base_model: {base_model}",
        "pipeline_tag: text-classification",
        "tags:",
        "- sentiment-analysis",
        "- uzbek",
        "- uzum-market",
        "---",
    ]


def build_model_card(run_dir: Path, repo_id: str, license_id: str = DEFAULT_LICENSE) -> str:
    """run_dir'dagi sozlama va metrikalardan HF formatidagi README.md matnini yaratadi."""
    train_config = _read_json(run_dir / "train_config.json")
    if train_config is None:
        raise FileNotFoundError(
            f"{run_dir / 'train_config.json'} topilmadi: bu o'qitilgan model papkasimi?"
        )
    run_metrics = _read_json(run_dir / "metrics.json") or {}
    test_metrics = _read_json(TRANSFORMER_REPORTS_DIR / "test_metrics.json")
    baseline_metrics = _read_json(BASELINE_REPORTS_DIR / "test_metrics.json")
    split_note = "test" if test_metrics else "val (test natijasi hali yo'q)"
    model_metrics = test_metrics or run_metrics.get("val")
    lines = _front_matter(train_config["model_name"], license_id) + [
        "",
        f"# {repo_id.split('/')[-1]}",
        "",
        "O'zbekcha mahsulot sharhlari (Uzum Market) uchun sentiment klassifikatori: "
        "**negative / neutral / positive**. "
        f"`{train_config['model_name']}` asosida fine-tune qilingan.",
        "",
        f"Loyiha kodi: {GITHUB_URL}",
        "",
        "## Maqsad",
        "",
        "Marketplace sharhlarining umumiy kayfiyatini aniqlash: mahsulot sifati monitoringi, "
        "salbiy sharhlarni tez topish, analitika. Label yulduzlardan olingan: "
        "1-2★ negative, 3★ neutral, 4-5★ positive.",
        "",
        f"## Natijalar ({split_note})",
        "",
        "Asosiy metrika - macro-F1 (sinflar nomutanosib: positive ~72%, neutral ~5%).",
        "",
        "| Model | Macro-F1 | Accuracy | F1 negative | F1 neutral | F1 positive |",
        "|---|:-:|:-:|:-:|:-:|:-:|",
        _metrics_row("TF-IDF + LogReg (baseline, test)", baseline_metrics),
        _metrics_row(f"**Bu model** ({split_note})", model_metrics),
        "",
        "## O'qitish",
        "",
        f"- Ma'lumot: [{HF_DATASET_ID}](https://huggingface.co/datasets/{HF_DATASET_ID}) (MIT), "
        "deduplikatsiya va harfsiz matnlarni olib tashlashdan keyin stratified 80/10/10.",
        f"- Train hajmi: {run_metrics.get('train_size', '-')}, "
        f"max_length {train_config.get('max_length')}, "
        f"lr {train_config.get('lr')}, batch {train_config.get('batch_size')}, "
        f"epochs {train_config.get('epochs')}, "
        f"loss: og'irlikli cross-entropy ({train_config.get('class_weighting')}).",
        f"- O'qitish vaqti: {round(run_metrics.get('train_seconds', 0) / 60, 1)} daqiqa, "
        f"GPU: {run_metrics.get('gpu_name') or '-'}.",
        "",
        "## Cheklovlar",
        "",
        "- **Label shovqini:** yulduz va matn ko'pincha mos kelmaydi (\"zo'r ekan\" 1★). "
        "Baseline xatolarining ~28% i shunday edi, bu metrikaning shiftini pasaytiradi.",
        "- **Neutral sinf zaif:** 3★ sharhlar odatda yumshoq shikoyat yoki maqtov, "
        "neutral bashoratiga ehtiyotkorlik bilan qarang.",
        "- **Faqat Uzum Market domeni:** boshqa turdagi matnlarda sifat noma'lum.",
        "- **Lotin yozuvi, kichik harf:** model kichik harfli, normallashtirilgan lotin "
        "matnlarda o'qitilgan. Kirill yozuvi va ruscha matnlarda natija yomonroq.",
        "",
        "## Foydalanish",
        "",
        "Kirish matnini o'qitishdagidek normallashtiring (kichik harf, apostroflar, o'/g' "
        "variantlari). Loyiha paketida bu avtomatik bajariladi:",
        "",
        "```python",
        "from uz_sentiment.predict import load_model",
        "",
        f'predictor = load_model("{repo_id}", backend="transformer")',
        'predictor.predict(["Zo\'r ekan, tez yetib keldi!"])',
        "```",
        "",
        "Faqat `transformers` bilan:",
        "",
        "```python",
        "from transformers import pipeline",
        "",
        f'classifier = pipeline("text-classification", model="{repo_id}", top_k=None)',
        'classifier("zo\'r ekan, tez yetib keldi")',
        "```",
        "",
    ]
    return "\n".join(lines)


def write_model_card(run_dir: Path, repo_id: str, license_id: str = DEFAULT_LICENSE) -> Path:
    """Model card'ni run_dir/README.md ga yozadi."""
    path = run_dir / MODEL_CARD_FILENAME
    path.write_text(build_model_card(run_dir, repo_id, license_id), encoding="utf-8")
    return path


def push(run_dir: Path, repo_id: str, token: str, private: bool) -> str:
    """Repo yaratadi (bo'lsa, qayta ishlatadi) va papkani yuklaydi. Repo URL'ini qaytaradi."""
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(run_dir),
        repo_id=repo_id,
        commit_message="uz-sentiment: fine-tune qilingan model",
    )
    return f"https://huggingface.co/{repo_id}"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Buyruq qatori argumentlarini o'qiydi."""
    parser = argparse.ArgumentParser(description="Modelni HuggingFace Hub'ga yuklaydi.")
    parser.add_argument("run_dir", type=Path, help="models/transformer/<run_id> papkasi")
    parser.add_argument("repo_id", help="Masalan: Xusanbek0039/uz-sentiment-tahrirchi")
    parser.add_argument("--private", action="store_true", help="Yopiq repo yaratish")
    parser.add_argument("--license", default=DEFAULT_LICENSE, help="Model card litsenziyasi")
    parser.add_argument(
        "--card-only", action="store_true", help="Faqat README.md yaratish, yuklamaslik"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Model card yaratadi va (agar --card-only bo'lmasa) Hub'ga yuklaydi."""
    args = parse_args(argv)
    if not args.run_dir.is_dir():
        print(f"Xato: papka topilmadi: {args.run_dir}", file=sys.stderr)
        return 1
    try:
        token = None if args.card_only else get_token()
        card = write_model_card(args.run_dir, args.repo_id, args.license)
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"Xato: {exc}", file=sys.stderr)
        return 1
    print(f"Model card yozildi: {card}")
    if args.card_only:
        return 0
    print(f"Yuklandi: {push(args.run_dir, args.repo_id, token, args.private)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
