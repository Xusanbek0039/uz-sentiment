"""Transformer o'qitish sozlamalari: TrainConfig va standart giperparametrlar."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from uz_sentiment.config import RANDOM_SEED, TRANSFORMER_MODELS_DIR

WEIGHTING_SCHEMES: tuple[str, ...] = ("none", "balanced", "sqrt")
DEFAULT_LR: float = 2e-5

# max_length tanlash qoidasi: 99-persentilni qamrab oladigan, 8 ga karrali, 128 dan oshmagan
MAX_LENGTH_MULTIPLE: int = 8
MAX_LENGTH_CAP: int = 128
TOKEN_LENGTH_PERCENTILES: tuple[int, ...] = (50, 90, 95, 99)

# Smoke test (--subset) uchun val hajmi: train subset'ning shu ulushi
SUBSET_VAL_FRACTION: float = 0.25

# Birinchi qadamlar tezligidan butun o'qitish vaqtini baholash
TIME_ESTIMATE_STEP: int = 200
MAX_EXPECTED_HOURS: float = 2.0

LOGGING_STEPS: int = 100

# Tensor yadrosiz GPU'lar: fp16 autocast bu kartalarda fp32 dan sekin (GTX 1650 da ~5x sekin
# o'lchandi), shuning uchun avtomatik rejimda fp16 yoqilmaydi
FP16_SLOW_GPU_MARKERS: tuple[str, ...] = ("GTX 16",)

# Inference: bir martada nechta matn modeldan o'tadi
INFERENCE_BATCH_SIZE: int = 64

# Model ID -> qisqa nom (run_id uchun)
MODEL_SHORT_NAMES: dict[str, str] = {
    "tahrirchi/tahrirchi-bert-base": "tahrirchi-base",
    "tahrirchi/tahrirchi-bert-small": "tahrirchi-small",
    "xlm-roberta-base": "xlmr-base",
    "FacebookAI/xlm-roberta-base": "xlmr-base",
}

# "Zo'r" / "zo'r" tokenizatsiyasini tekshirish uchun so'zlar
CASING_PROBES: tuple[str, ...] = ("Zo'r", "zo'r", "Yaxshi", "yaxshi", "zo'r ekan, rahmat")


@dataclass
class TrainConfig:
    """Bitta transformer tajribasining barcha sozlamalari."""

    model_name: str = "tahrirchi/tahrirchi-bert-base"
    max_length: int | None = None
    batch_size: int = 32
    lr: float = DEFAULT_LR
    epochs: int = 3
    warmup_ratio: float = 0.06
    weight_decay: float = 0.01
    class_weighting: str = "balanced"
    seed: int = RANDOM_SEED
    output_dir: Path = field(default=TRANSFORMER_MODELS_DIR)
    subset: int | None = None
    fp16: bool | None = None
    gradient_accumulation_steps: int = 1
    early_stopping_patience: int = 1
    group_by_length: bool = True
    # Kichik GPU uchun: so'z embedding jadvali o'qitilmaydi (XLM-R da 192M parametr)
    freeze_embeddings: bool = False
    experiment_id: str | None = None

    def __post_init__(self) -> None:
        if self.class_weighting not in WEIGHTING_SCHEMES:
            raise ValueError(
                f"Noma'lum class_weighting: {self.class_weighting!r}. Mumkin: {WEIGHTING_SCHEMES}"
            )
        if self.max_length is not None and not 8 <= self.max_length <= 512:
            raise ValueError(f"max_length 8 va 512 oralig'ida bo'lishi kerak: {self.max_length}")
        self.output_dir = Path(self.output_dir)

    @property
    def run_id(self) -> str:
        """Natija papkasi nomi: model qisqa nomi + weighting (+ nostandart lr, + subset)."""
        short = MODEL_SHORT_NAMES.get(self.model_name, self.model_name.split("/")[-1])
        lr = f"_lr{self.lr:g}" if self.lr != DEFAULT_LR else ""
        frozen = "_frozenemb" if self.freeze_embeddings else ""
        subset = f"_subset{self.subset}" if self.subset else ""
        return f"{short}_{self.class_weighting}{lr}{frozen}{subset}"

    @property
    def run_dir(self) -> Path:
        """Model, tokenizer va metrikalar saqlanadigan papka."""
        return self.output_dir / self.run_id

    def resolved_fp16(self) -> bool:
        """fp16 berilmagan bo'lsa: CUDA bor va GPU tez fp16'ni qo'llasa True."""
        if self.fp16 is not None:
            return self.fp16
        return fast_fp16_available()

    def to_dict(self) -> dict[str, Any]:
        """JSON uchun lug'at (Path satrga aylantiriladi)."""
        data = asdict(self)
        data["output_dir"] = str(self.output_dir)
        data["run_id"] = self.run_id
        return data


def fast_fp16_available() -> bool:
    """CUDA GPU bor va u fp16 da tezroq ishlaydi (compute capability >= 7.0, GTX 16xx emas)."""
    import torch

    if not torch.cuda.is_available():
        return False
    name = torch.cuda.get_device_name(0)
    slow = any(marker in name for marker in FP16_SLOW_GPU_MARKERS)
    return torch.cuda.get_device_capability(0) >= (7, 0) and not slow
