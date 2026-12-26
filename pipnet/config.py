from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / 'configs' / 'models.json'


@dataclass
class ModelConfig:
    name: str
    dataset: str
    backbone: str = 'resnet18'
    num_lms: int = 68
    num_nb: int = 10
    input_size: int = 256
    net_stride: int = 32
    meanface: str = 'configs/meanfaces/300w_gssl.txt'
    weights: str = 'weights/pipnet_300w_celeba_r18.pth'
    curriculum: bool = False
    batch_size: int = 16
    init_lr: float = 1e-4
    num_epochs: int = 60
    decay_steps: List[int] = field(default_factory=lambda: [30, 50])
    criterion_cls: str = 'l2'
    criterion_reg: str = 'l1'
    cls_loss_weight: float = 10.0
    reg_loss_weight: float = 1.0
    pretrained: bool = True
    use_gpu: bool = True
    gpu_id: int = 0

    def resolve_path(self, rel_or_abs: str) -> str:
        p = Path(rel_or_abs)
        return str(p if p.is_absolute() else PROJECT_ROOT / p)

    @property
    def meanface_path(self) -> str:
        return self.resolve_path(self.meanface)

    @property
    def weights_path(self) -> str:
        return self.resolve_path(self.weights)


def list_models(config_file: Optional[str] = None) -> List[str]:
    cfg_path = Path(config_file) if config_file else DEFAULT_CONFIG_FILE
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return list(json.load(f).keys())


def load_config(model_name: str, config_file: Optional[str] = None, **overrides) -> ModelConfig:
    cfg_path = Path(config_file) if config_file else DEFAULT_CONFIG_FILE
    with open(cfg_path, 'r', encoding='utf-8') as f:
        all_cfgs = json.load(f)

    if model_name not in all_cfgs:
        available = ', '.join(all_cfgs.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")

    data = dict(all_cfgs[model_name])
    data['name'] = model_name
    for k, v in overrides.items():
        if v is not None and hasattr(ModelConfig, k):
            data[k] = v
    return ModelConfig(**data)
