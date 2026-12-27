import argparse
import logging
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipnet.config import list_models, load_config
from pipnet.models import build_model
from pipnet.utils import compute_fr_and_auc, compute_nme, forward_pip, get_label, get_meanface

NORM_INDICES = {
    '300W': [36, 45],
    'data_300W': [36, 45],
    'data_300W_WFLW': [36, 45],
    'data_300W_COFW_WFLW': [36, 45],
    'data_300W_CELEBA': [36, 45],
    'COFW': [8, 9],
    'WFLW': [60, 72],
    'LaPa': [66, 79],
    'AFLW': None,
}


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate PIPNet on benchmark datasets')
    parser.add_argument('-m', '--model', required=True, help=f'Model preset ({", ".join(list_models())})')
    parser.add_argument('--labels', default='test.txt', help='Test label file under data/<dataset>/')
    parser.add_argument('--images', default='images_test', help='Test images folder under data/<dataset>/')
    parser.add_argument('-w', '--weights', default=None, help='Override weights path')
    parser.add_argument('--device', default=None, help='Device, e.g. cpu or cuda:0')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.model, weights=args.weights)

    log_dir = PROJECT_ROOT / 'outputs' / 'logs' / cfg.name
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=str(log_dir / 'eval.log'), level=logging.INFO)

    _, reverse_index1, reverse_index2, max_len = get_meanface(cfg.meanface_path, cfg.num_nb)

    device = torch.device(args.device) if args.device else torch.device(
        'cuda:0' if (cfg.use_gpu and torch.cuda.is_available()) else 'cpu'
    )

    net = build_model(
        backbone=cfg.backbone,
        num_nb=cfg.num_nb,
        num_lms=cfg.num_lms,
        input_size=cfg.input_size,
        net_stride=cfg.net_stride,
        pretrained=False,
    ).to(device)

    state_dict = torch.load(cfg.weights_path, map_location=device)
    net.load_state_dict(state_dict)

    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    preprocess = transforms.Compose([
        transforms.Resize((cfg.input_size, cfg.input_size)),
        transforms.ToTensor(),
        normalize,
    ])

    norm_idx = NORM_INDICES.get(cfg.dataset)
    labels = get_label(cfg.dataset, args.labels)

    nmes_merge = []
    time_all = 0.0
    for image_name, lms_gt in labels:
        if norm_idx is not None:
            pts = lms_gt.reshape(-1, 2)
            norm = np.linalg.norm(pts[norm_idx[0]] - pts[norm_idx[1]])
        else:
            norm = 1.0

        image_path = os.path.join('data', cfg.dataset, args.images, image_name)
        image = cv2.imread(image_path)
        image = cv2.resize(image, (cfg.input_size, cfg.input_size))
        inputs = preprocess(Image.fromarray(image[:, :, ::-1].astype('uint8'), 'RGB')).unsqueeze(0).to(device)

        t1 = time.time()
        lms_x, lms_y, nb_x, nb_y, _, _ = forward_pip(
            net, inputs, preprocess, cfg.input_size, cfg.net_stride, cfg.num_nb
        )
        tmp_nb_x = nb_x[reverse_index1, reverse_index2].view(cfg.num_lms, max_len)
        tmp_nb_y = nb_y[reverse_index1, reverse_index2].view(cfg.num_lms, max_len)
        tmp_x = torch.mean(torch.cat((lms_x, tmp_nb_x), dim=1), dim=1).view(-1, 1)
        tmp_y = torch.mean(torch.cat((lms_y, tmp_nb_y), dim=1), dim=1).view(-1, 1)
        lms_pred_merge = torch.cat((tmp_x, tmp_y), dim=1).flatten().cpu().numpy()
        time_all += time.time() - t1

        nmes_merge.append(compute_nme(lms_pred_merge, lms_gt, norm))

    print('Total inference time:', time_all)
    print('Image num:', len(labels))
    print('Average inference time:', time_all / max(len(labels), 1))
    mean_nme = float(np.mean(nmes_merge))
    fr, auc = compute_fr_and_auc(nmes_merge)
    print(f'nme: {mean_nme}')
    print(f'fr : {fr}')
    print(f'auc: {auc}')
    logging.info(f'nme: {mean_nme} | fr: {fr} | auc: {auc}')


if __name__ == '__main__':
    main()
