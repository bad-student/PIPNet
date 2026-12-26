import os
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as transforms

from .config import PROJECT_ROOT, ModelConfig, load_config
from .detector import YuNetDetector
from .models import build_model
from .utils import forward_pip, get_meanface


class PIPNetPredictor:
    """End-to-end face detection (YuNet) + facial landmark detection (PIPNet)."""

    def __init__(
        self,
        model_name: str = '300w_celeba_r18',
        weights_path: Optional[str] = None,
        yunet_path: Optional[str] = None,
        score_threshold: float = 0.6,
        det_box_scale: float = 1.2,
        device: Optional[str] = None,
    ):
        self.cfg: ModelConfig = load_config(model_name, weights=weights_path)
        if device is None:
            self.device = torch.device('cuda:0' if (self.cfg.use_gpu and torch.cuda.is_available()) else 'cpu')
        else:
            self.device = torch.device(device)

        self.det_box_scale = det_box_scale
        self.score_threshold = score_threshold

        _, self.reverse_index1, self.reverse_index2, self.max_len = get_meanface(
            self.cfg.meanface_path, self.cfg.num_nb
        )

        self.net = build_model(
            backbone=self.cfg.backbone,
            num_nb=self.cfg.num_nb,
            num_lms=self.cfg.num_lms,
            input_size=self.cfg.input_size,
            net_stride=self.cfg.net_stride,
            pretrained=False,
        ).to(self.device)

        w_path = self.cfg.weights_path
        if not os.path.exists(w_path):
            raise FileNotFoundError(f"PIPNet weights not found at '{w_path}'.")
        state_dict = torch.load(w_path, map_location=self.device)
        self.net.load_state_dict(state_dict)
        self.net.eval()

        yunet_model = yunet_path or str(PROJECT_ROOT / 'weights' / 'face_detection_yunet_2023mar.onnx')
        self.detector = YuNetDetector(yunet_model, score_threshold=score_threshold)

        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.preprocess = transforms.Compose([
            transforms.Resize((self.cfg.input_size, self.cfg.input_size)),
            transforms.ToTensor(),
            normalize,
        ])

    def predict(self, image_bgr: np.ndarray, thresh: Optional[float] = None) -> List[Dict]:
        """Run detection & landmark prediction on a BGR image."""
        img_h, img_w = image_bgr.shape[:2]
        detections, _ = self.detector.detect(image_bgr, thresh=thresh)
        results = []

        for det in detections:
            score = det[1]
            det_xmin, det_ymin, det_width, det_height = det[2], det[3], det[4], det[5]
            det_xmax = det_xmin + det_width - 1
            det_ymax = det_ymin + det_height - 1

            # Scale and align top margin for PIPNet crop distribution
            det_xmin -= int(det_width * (self.det_box_scale - 1) / 2)
            det_ymin += int(det_height * (self.det_box_scale - 1) / 2)
            det_xmax += int(det_width * (self.det_box_scale - 1) / 2)
            det_ymax += int(det_height * (self.det_box_scale - 1) / 2)

            det_xmin = max(det_xmin, 0)
            det_ymin = max(det_ymin, 0)
            det_xmax = min(det_xmax, img_w - 1)
            det_ymax = min(det_ymax, img_h - 1)
            det_width = det_xmax - det_xmin + 1
            det_height = det_ymax - det_ymin + 1
            if det_width <= 1 or det_height <= 1:
                continue

            crop = image_bgr[det_ymin:det_ymax, det_xmin:det_xmax, :]
            crop = cv2.resize(crop, (self.cfg.input_size, self.cfg.input_size))
            inputs = Image.fromarray(crop[:, :, ::-1].astype('uint8'), 'RGB')
            inputs = self.preprocess(inputs).unsqueeze(0).to(self.device)

            lms_x, lms_y, nb_x, nb_y, _, _ = forward_pip(
                self.net, inputs, self.preprocess, self.cfg.input_size, self.cfg.net_stride, self.cfg.num_nb
            )
            tmp_nb_x = nb_x[self.reverse_index1, self.reverse_index2].view(self.cfg.num_lms, self.max_len)
            tmp_nb_y = nb_y[self.reverse_index1, self.reverse_index2].view(self.cfg.num_lms, self.max_len)
            merged_x = torch.mean(torch.cat((lms_x, tmp_nb_x), dim=1), dim=1)
            merged_y = torch.mean(torch.cat((lms_y, tmp_nb_y), dim=1), dim=1)

            pts_x = merged_x.cpu().numpy() * det_width + det_xmin
            pts_y = merged_y.cpu().numpy() * det_height + det_ymin
            landmarks = np.stack([pts_x, pts_y], axis=1)

            results.append({
                'bbox': (det_xmin, det_ymin, det_xmax, det_ymax),
                'score': score,
                'landmarks': landmarks,
            })

        return results

    @staticmethod
    def draw(
        image_bgr: np.ndarray,
        results: List[Dict],
        box_color: Tuple[int, int, int] = (0, 0, 255),
        point_color: Tuple[int, int, int] = (0, 0, 255),
    ) -> np.ndarray:
        vis = image_bgr.copy()
        for item in results:
            x1, y1, x2, y2 = item['bbox']
            cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
            for x, y in item['landmarks']:
                cv2.circle(vis, (int(x), int(y)), 1, point_color, 2)
        return vis
