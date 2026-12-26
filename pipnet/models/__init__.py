from pathlib import Path
import torch
import torchvision.models as models

from .mobilenetv3 import mobilenetv3_large
from .pipnet import (
    Pip_mbnetv2,
    Pip_mbnetv3,
    Pip_resnet18,
    Pip_resnet50,
    Pip_resnet101,
)
from .pipnet_gssl import Pip_resnet18 as Pip_resnet18_gssl


def _make_tv_backbone(builder, pretrained: bool):
    try:
        weights = 'DEFAULT' if pretrained else None
        return builder(weights=weights)
    except TypeError:
        return builder(pretrained=pretrained)


def build_model(
    backbone: str,
    num_nb: int,
    num_lms: int = 68,
    input_size: int = 256,
    net_stride: int = 32,
    pretrained: bool = False,
    gssl: bool = False,
    mbnetv3_weights: str = 'weights/mobilenetv3_large.pth',
):
    if gssl:
        if backbone != 'resnet18':
            raise ValueError(f"GSSL currently only supports resnet18, got '{backbone}'")
        base = _make_tv_backbone(models.resnet18, pretrained)
        return Pip_resnet18_gssl(base, num_nb, num_lms=num_lms, input_size=input_size, net_stride=net_stride)

    if backbone == 'resnet18':
        base = _make_tv_backbone(models.resnet18, pretrained)
        return Pip_resnet18(base, num_nb, num_lms=num_lms, input_size=input_size, net_stride=net_stride)
    if backbone == 'resnet50':
        base = _make_tv_backbone(models.resnet50, pretrained)
        return Pip_resnet50(base, num_nb, num_lms=num_lms, input_size=input_size, net_stride=net_stride)
    if backbone == 'resnet101':
        base = _make_tv_backbone(models.resnet101, pretrained)
        return Pip_resnet101(base, num_nb, num_lms=num_lms, input_size=input_size, net_stride=net_stride)
    if backbone == 'mobilenet_v2':
        base = _make_tv_backbone(models.mobilenet_v2, pretrained)
        return Pip_mbnetv2(base, num_nb, num_lms=num_lms, input_size=input_size, net_stride=net_stride)
    if backbone == 'mobilenet_v3':
        base = mobilenetv3_large()
        if pretrained:
            w_path = Path(mbnetv3_weights)
            if not w_path.is_absolute():
                w_path = Path(__file__).resolve().parent.parent.parent / w_path
            base.load_state_dict(torch.load(str(w_path), map_location='cpu'))
        return Pip_mbnetv3(base, num_nb, num_lms=num_lms, input_size=input_size, net_stride=net_stride)

    raise ValueError(f"Unsupported backbone: '{backbone}'")


__all__ = [
    'build_model',
    'Pip_resnet18',
    'Pip_resnet50',
    'Pip_resnet101',
    'Pip_mbnetv2',
    'Pip_mbnetv3',
    'Pip_resnet18_gssl',
    'mobilenetv3_large',
]
