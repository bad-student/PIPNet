import argparse
import logging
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
    parser.add_argument('-m', '--model', default='300w_wflw_r18', help=f'Model preset ({", ".join(list_models())})')
    parser.add_argument('--workers', type=int, default=8, help='DataLoader num_workers')
    parser.add_argument('--save-interval', type=int, default=10, help='Save checkpoint every N epochs')
    return parser.parse_args()


def log_both(msg: str):
    print(msg, flush=True)
    logging.info(msg)


def evaluate_gssl(net, cfg, data_dir: Path, preprocess, reverse_index1, reverse_index2, max_len, device):
    norm_indices = [36, 45]
    results = {}
    for test_data in ['300W', 'COFW', 'WFLW']:
        label_file = data_dir / f'test_{test_data}.txt'
        if not label_file.exists():
            continue
        labels = get_label(cfg.dataset, f'test_{test_data}.txt')
        nmes = []
        for image_name, lms_gt in labels:
            image_path = data_dir / f'images_test_{test_data}' / image_name
            image = cv2.resize(cv2.imread(str(image_path)), (cfg.input_size, cfg.input_size))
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
        mean_nme = float(np.mean(nmes))
        results[test_data] = mean_nme
        log_both(f'[Eval] {test_data} nme: {mean_nme:.6f}')
    return results


def update_top_checkpoints(net, eval_results, best_score, save_dir: Path, phase_name: str):
    torch.save(net.state_dict(), str(save_dir / 'final.pth'))
    if not eval_results:
        return best_score
    avg_nme = float(np.mean(list(eval_results.values())))
    log_both(f'[{phase_name}] mean_eval_nme: {avg_nme:.6f} (best: {min(best_score, avg_nme):.6f})')
    if avg_nme < best_score:
        best_score = avg_nme
        best_path = save_dir / 'best.pth'
        torch.save(net.state_dict(), str(best_path))
        log_both(f'[{phase_name}] {best_path} saved (new best mean_eval_nme={best_score:.6f})')
    return best_score


def main():
    args = parse_args()
    cfg = load_config(args.model)

    data_dir = PROJECT_ROOT / 'data' / cfg.dataset
    train_img_dir = data_dir / 'images_train'
    save_dir = PROJECT_ROOT / 'outputs' / 'checkpoints' / cfg.name
    log_dir = PROJECT_ROOT / 'outputs' / 'logs' / cfg.name
    save_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(log_dir / 'train.log'), level=logging.INFO)

    task_type_list = ['cls3', 'cls2', 'std', 'std', 'std'] if cfg.curriculum else ['std'] * 3
    meanface_indices, reverse_index1, reverse_index2, max_len = get_meanface(cfg.meanface_path, cfg.num_nb)

    device = torch.device('cuda' if (cfg.use_gpu and torch.cuda.is_available()) else 'cpu')
    criterion_cls = nn.MSELoss(reduction='sum') if cfg.criterion_cls == 'l2' else nn.L1Loss(reduction='sum')
    criterion_reg = nn.L1Loss(reduction='sum') if cfg.criterion_reg == 'l1' else nn.MSELoss(reduction='sum')

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    train_tf = transforms.Compose([transforms.RandomGrayscale(0.2), transforms.ToTensor(), normalize])
    eval_tf = transforms.Compose([transforms.Resize((cfg.input_size, cfg.input_size)), transforms.ToTensor(), normalize])

    best_score = float('inf')

    # Phase 0: initial supervised training on labeled 300W
    log_both('===================================================')
    log_both('[Phase init] Supervised warmup on train_300W.txt')
    init_dir = save_dir / 'init'
    init_dir.mkdir(parents=True, exist_ok=True)

    net = build_model(
        cfg.backbone, cfg.num_nb, cfg.num_lms, cfg.input_size, cfg.net_stride, pretrained=cfg.pretrained, gssl=True
    ).to(device)
    optimizer = optim.Adam(net.parameters(), lr=cfg.init_lr)
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.decay_steps, gamma=0.1)

    labels = get_label(cfg.dataset, 'train_300W.txt', 'std')
    train_data = ImageFolder_pip(
        str(train_img_dir),
        labels, cfg.input_size, cfg.num_lms, cfg.net_stride, POINTS_FLIP_68, meanface_indices, train_tf,
    )
    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True
    )
    train_model(
        'pip', net, train_loader, criterion_cls, criterion_reg,
        cfg.cls_loss_weight, cfg.reg_loss_weight, cfg.num_nb, optimizer, cfg.num_epochs, scheduler, str(init_dir), args.save_interval, device,
    )
    eval_results = evaluate_gssl(net, cfg, data_dir, eval_tf, reverse_index1, reverse_index2, max_len, device)
    best_score = update_top_checkpoints(net, eval_results, best_score, save_dir, 'Phase init')

    if cfg.dataset == 'data_300W_COFW_WFLW':
        est_data_list = ['COFW', 'WFLW']
    elif cfg.dataset == 'data_300W_WFLW':
        est_data_list = ['WFLW']
    else:
        est_data_list = ['CELEBA']

    for ti, task_type in enumerate(task_type_list):
        phase_name = f'iter{ti}_{task_type}'
        phase_dir = save_dir / phase_name
        phase_dir.mkdir(parents=True, exist_ok=True)
        log_both('===================================================')
        log_both(f'[Iter {ti}/{len(task_type_list) - 1}] task_type={task_type} | save_dir={phase_dir}')

        est_preds = []
        for est_data in est_data_list:
            unlabeled_list = get_label(cfg.dataset, f'train_{est_data}.txt')
            total_u = len(unlabeled_list)
            log_both(f'[{phase_name}] Generating pseudo-labels for {est_data} ({total_u} images)...')
            for idx, label in enumerate(unlabeled_list, start=1):
                image_name = label[0]
                image_path = train_img_dir / image_name
                image = cv2.resize(cv2.imread(str(image_path)), (cfg.input_size, cfg.input_size))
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
                if idx % 1000 == 0 or idx == total_u:
                    log_both(f'[{phase_name}] Pseudo-label {est_data}: {idx}/{total_u}')

        net = build_model(
            cfg.backbone, cfg.num_nb, cfg.num_lms, cfg.input_size, cfg.net_stride, pretrained=cfg.pretrained, gssl=True
        ).to(device)
        optimizer = optim.Adam(net.parameters(), lr=cfg.init_lr)
        scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.decay_steps, gamma=0.1)

        labels = get_label(cfg.dataset, 'train_300W.txt', 'std') + est_preds
        train_data = ImageFolder_pip(
            str(train_img_dir),
            labels, cfg.input_size, cfg.num_lms, cfg.net_stride, POINTS_FLIP_68, meanface_indices, train_tf,
        )
        train_loader = torch.utils.data.DataLoader(
            train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True
        )
        train_model(
            'pip', net, train_loader, criterion_cls, criterion_reg,
            cfg.cls_loss_weight, cfg.reg_loss_weight, cfg.num_nb, optimizer, cfg.num_epochs, scheduler, str(phase_dir), args.save_interval, device,
        )
        eval_results = evaluate_gssl(net, cfg, data_dir, eval_tf, reverse_index1, reverse_index2, max_len, device)
        best_score = update_top_checkpoints(net, eval_results, best_score, save_dir, phase_name)


if __name__ == '__main__':
    main()
