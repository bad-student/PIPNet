import argparse
import logging
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipnet.config import list_models, load_config
from pipnet.dataset import ImageFolder_pip
from pipnet.models import build_model
from pipnet.utils import get_label, get_meanface, train_model

POINTS_FLIP = {
    'data_300W': (np.array([
        17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 28, 29, 30, 31,
        36, 35, 34, 33, 32, 46, 45, 44, 43, 48, 47, 40, 39, 38, 37,
        42, 41, 55, 54, 53, 52, 51, 50, 49, 60, 59, 58, 57, 56,
        65, 64, 63, 62, 61, 68, 67, 66,
    ]) - 1).tolist(),
    'WFLW': [
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16,
        15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        46, 45, 44, 43, 42, 50, 49, 48, 47, 37, 36, 35, 34, 33, 41, 40, 39, 38,
        51, 52, 53, 54, 59, 58, 57, 56, 55, 72, 71, 70, 69, 68, 75, 74, 73,
        64, 63, 62, 61, 60, 67, 66, 65, 82, 81, 80, 79, 78, 77, 76,
        87, 86, 85, 84, 83, 92, 91, 90, 89, 88, 95, 94, 93, 97, 96,
    ],
    'COFW': (np.array([
        2, 1, 4, 3, 7, 8, 5, 6, 10, 9, 12, 11, 15, 16, 13, 14,
        18, 17, 20, 19, 21, 22, 24, 23, 25, 26, 27, 28, 29,
    ]) - 1).tolist(),
    'AFLW': (np.array([
        6, 5, 4, 3, 2, 1, 12, 11, 10, 9, 8, 7, 15, 14, 13, 18, 17, 16, 19,
    ]) - 1).tolist(),
    'LaPa': (np.array([
        33, 32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17,
        16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        47, 46, 45, 44, 43, 51, 50, 49, 48, 38, 37, 36, 35, 34, 42, 41, 40, 39,
        52, 53, 54, 55, 66, 65, 64, 63, 62, 61, 60, 59, 58, 57, 56,
        80, 79, 78, 77, 76, 83, 82, 81, 84, 71, 70, 69, 68, 67, 74, 73, 72, 75,
        91, 90, 89, 88, 87, 86, 85, 96, 95, 94, 93, 92, 101, 100, 99, 98, 97,
        104, 103, 102, 106, 105,
    ]) - 1).tolist(),
}


POINTS_FLIP['300W'] = POINTS_FLIP['data_300W']


def parse_args():
    parser = argparse.ArgumentParser(description='Single-GPU supervised training for PIPNet')
    parser.add_argument('-m', '--model', required=True, help=f'Model preset ({", ".join(list_models())})')
    parser.add_argument('--workers', type=int, default=8, help='DataLoader num_workers')
    parser.add_argument('--save-interval', type=int, default=10, help='Save checkpoint every N epochs')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.model)

    save_dir = PROJECT_ROOT / 'outputs' / 'checkpoints' / cfg.name
    log_dir = PROJECT_ROOT / 'outputs' / 'logs' / cfg.name
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(log_dir / 'train.log'), level=logging.INFO)

    meanface_indices, _, _, _ = get_meanface(cfg.meanface_path, cfg.num_nb)

    device = torch.device('cuda' if (cfg.use_gpu and torch.cuda.is_available()) else 'cpu')
    net = build_model(
        backbone=cfg.backbone,
        num_nb=cfg.num_nb,
        num_lms=cfg.num_lms,
        input_size=cfg.input_size,
        net_stride=cfg.net_stride,
        pretrained=cfg.pretrained,
    ).to(device)

    criterion_cls = nn.MSELoss() if cfg.criterion_cls == 'l2' else nn.L1Loss()
    criterion_reg = nn.L1Loss() if cfg.criterion_reg == 'l1' else nn.MSELoss()

    points_flip = POINTS_FLIP[cfg.dataset]
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    optimizer = optim.Adam(net.parameters(), lr=cfg.init_lr, weight_decay=0 if cfg.pretrained else 5e-4)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.decay_steps, gamma=0.1)

    labels = get_label(cfg.dataset, 'train.txt')
    train_data = ImageFolder_pip(
        os.path.join('data', cfg.dataset, 'images_train'),
        labels,
        cfg.input_size,
        cfg.num_lms,
        cfg.net_stride,
        points_flip,
        meanface_indices,
        transforms.Compose([transforms.RandomGrayscale(0.2), transforms.ToTensor(), normalize]),
    )
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True
    )

    train_model(
        'pip',
        net,
        train_loader,
        criterion_cls,
        criterion_reg,
        cfg.cls_loss_weight,
        cfg.reg_loss_weight,
        cfg.num_nb,
        optimizer,
        cfg.num_epochs,
        scheduler,
        str(save_dir),
        args.save_interval,
        device,
    )


if __name__ == '__main__':
    main()
