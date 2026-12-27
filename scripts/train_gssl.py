import argparse
import logging
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torch.utils.data
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipnet.config import list_models, load_config
from pipnet.dataset_gssl import ImageFolder_pip
from pipnet.models import build_model
from pipnet.utils_gssl import compute_nme, forward_pip, get_label, get_meanface, train_model

POINTS_FLIP_68 = (np.array([
    17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
    27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 28, 29, 30, 31,
    36, 35, 34, 33, 32, 46, 45, 44, 43, 48, 47, 40, 39, 38, 37,
    42, 41, 55, 54, 53, 52, 51, 50, 49, 60, 59, 58, 57, 56,
    65, 64, 63, 62, 61, 68, 67, 66,
]) - 1).tolist()


def parse_args():
    parser = argparse.ArgumentParser(description='Single-GPU GSSL semi-supervised training for PIPNet')
    parser.add_argument('-m', '--model', default='300w_celeba_r18', help=f'Model preset ({", ".join(list_models())})')
    parser.add_argument('--workers', type=int, default=8, help='DataLoader num_workers')
    parser.add_argument('--save-interval', type=int, default=10, help='Save checkpoint every N epochs')
    return parser.parse_args()


def evaluate_gssl(net, cfg, preprocess, reverse_index1, reverse_index2, max_len, device):
    norm_indices = [36, 45]
    for test_data in ['300W', 'COFW', 'WFLW']:
        label_file = os.path.join('data', cfg.dataset, f'test_{test_data}.txt')
        if not os.path.exists(label_file):
            continue
        labels = get_label(cfg.dataset, f'test_{test_data}.txt')
        nmes = []
        for image_name, lms_gt in labels:
            image_path = os.path.join('data', cfg.dataset, f'images_test_{test_data}', image_name)
            image = cv2.resize(cv2.imread(image_path), (cfg.input_size, cfg.input_size))
            inputs = preprocess(Image.fromarray(image[:, :, ::-1].astype('uint8'), 'RGB')).unsqueeze(0).to(device)
            lms_x, lms_y, nb_x, nb_y, _, _ = forward_pip(
                net, inputs, preprocess, cfg.input_size, cfg.net_stride, cfg.num_nb
            )
            pts = lms_gt.reshape(-1, 2)
            norm = np.linalg.norm(pts[norm_indices[0]] - pts[norm_indices[1]])
            tmp_nb_x = nb_x[reverse_index1, reverse_index2].view(cfg.num_lms, max_len)
            tmp_nb_y = nb_y[reverse_index1, reverse_index2].view(cfg.num_lms, max_len)
            tmp_x = torch.mean(torch.cat((lms_x, tmp_nb_x), dim=1), dim=1).view(-1, 1)
            tmp_y = torch.mean(torch.cat((lms_y, tmp_nb_y), dim=1), dim=1).view(-1, 1)
            lms_pred_merge = torch.cat((tmp_x, tmp_y), dim=1).flatten().cpu().numpy()
            nmes.append(compute_nme(lms_pred_merge, lms_gt, norm))
        print(f'{test_data} nme: {np.mean(nmes)}')
        logging.info(f'{test_data} nme: {np.mean(nmes)}')


def main():
    args = parse_args()
    cfg = load_config(args.model)

    save_dir = PROJECT_ROOT / 'outputs' / 'checkpoints' / cfg.name
    log_dir = PROJECT_ROOT / 'outputs' / 'logs' / cfg.name
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(log_dir / 'train.log'), level=logging.INFO)

    task_type_list = ['cls3', 'cls2', 'std', 'std', 'std'] if cfg.curriculum else ['std'] * 3
    meanface_indices, reverse_index1, reverse_index2, max_len = get_meanface(cfg.meanface_path, cfg.num_nb)

    device = torch.device('cuda' if (cfg.use_gpu and torch.cuda.is_available()) else 'cpu')
    criterion_cls = nn.MSELoss(reduction='sum') if cfg.criterion_cls == 'l2' else nn.L1Loss()
    criterion_reg = nn.L1Loss(reduction='sum') if cfg.criterion_reg == 'l1' else nn.MSELoss()

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.RandomGrayscale(0.2), transforms.ToTensor(), normalize])
    eval_tf = transforms.Compose([transforms.Resize((cfg.input_size, cfg.input_size)), transforms.ToTensor(), normalize])

    net = build_model(
        cfg.backbone, cfg.num_nb, cfg.num_lms, cfg.input_size, cfg.net_stride, pretrained=cfg.pretrained, gssl=True
    ).to(device)
    optimizer = optim.Adam(net.parameters(), lr=cfg.init_lr)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.decay_steps, gamma=0.1)

    labels = get_label(cfg.dataset, 'train_300W.txt', 'std')
    train_data = ImageFolder_pip(
        os.path.join('data', cfg.dataset, 'images_train'),
        labels, cfg.input_size, cfg.num_lms, cfg.net_stride, POINTS_FLIP_68, meanface_indices, train_tf,
    )
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True
    )
    train_model(
        'pip', net, train_loader, criterion_cls, criterion_reg,
        cfg.cls_loss_weight, cfg.reg_loss_weight, cfg.num_nb, optimizer, cfg.num_epochs, scheduler, str(save_dir), args.save_interval, device,
    )
    evaluate_gssl(net, cfg, eval_tf, reverse_index1, reverse_index2, max_len, device)

    if cfg.dataset == 'data_300W_COFW_WFLW':
        est_data_list = ['COFW', 'WFLW']
    elif cfg.dataset == 'data_300W_WFLW':
        est_data_list = ['WFLW']
    else:
        est_data_list = ['CELEBA']
    for ti, task_type in enumerate(task_type_list):
        print(f'Iter: {ti} | task_type: {task_type}')
        est_preds = []
        for est_data in est_data_list:
            for label in get_label(cfg.dataset, f'train_{est_data}.txt'):
                image_name = label[0]
                image_path = os.path.join('data', cfg.dataset, 'images_train', image_name)
                image = cv2.resize(cv2.imread(image_path), (cfg.input_size, cfg.input_size))
                inputs = eval_tf(Image.fromarray(image[:, :, ::-1].astype('uint8'), 'RGB')).unsqueeze(0).to(device)
                lms_x, lms_y, nb_x, nb_y, _, _ = forward_pip(
                    net, inputs, eval_tf, cfg.input_size, cfg.net_stride, cfg.num_nb
                )
                tmp_nb_x = nb_x[reverse_index1, reverse_index2].view(cfg.num_lms, max_len)
                tmp_nb_y = nb_y[reverse_index1, reverse_index2].view(cfg.num_lms, max_len)
                tmp_x = torch.mean(torch.cat((lms_x, tmp_nb_x), dim=1), dim=1).view(-1, 1)
                tmp_y = torch.mean(torch.cat((lms_y, tmp_nb_y), dim=1), dim=1).view(-1, 1)
                lms_pred_merge = torch.cat((tmp_x, tmp_y), dim=1).flatten().cpu().numpy()
                est_preds.append([image_name, task_type, lms_pred_merge])

        net = build_model(
            cfg.backbone, cfg.num_nb, cfg.num_lms, cfg.input_size, cfg.net_stride, pretrained=cfg.pretrained, gssl=True
        ).to(device)
        optimizer = optim.Adam(net.parameters(), lr=cfg.init_lr)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.decay_steps, gamma=0.1)

        labels = get_label(cfg.dataset, 'train_300W.txt', 'std') + est_preds
        train_data = ImageFolder_pip(
            os.path.join('data', cfg.dataset, 'images_train'),
            labels, cfg.input_size, cfg.num_lms, cfg.net_stride, POINTS_FLIP_68, meanface_indices, train_tf,
        )
        train_loader = torch.utils.data.DataLoader(
            train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True
        )
        train_model(
            'pip', net, train_loader, criterion_cls, criterion_reg,
            cfg.cls_loss_weight, cfg.reg_loss_weight, cfg.num_nb, optimizer, cfg.num_epochs, scheduler, str(save_dir), args.save_interval, device,
        )
        evaluate_gssl(net, cfg, eval_tf, reverse_index1, reverse_index2, max_len, device)


if __name__ == '__main__':
    main()
