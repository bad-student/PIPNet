# PIPNet (Pixel-in-Pixel Net)

PyTorch implementation of [Pixel-in-Pixel Net: Towards Efficient Facial Landmark Detection in the Wild](https://arxiv.org/abs/2003.03771) (IJCV 2021), refactored with **OpenCV YuNet** (`cv2.FaceDetectorYN`) as the face detector and a clean modular package layout.

## Project Structure

```text
PIPNet/
├── configs/
│   ├── models.json                  # Unified model presets (backbone, landmarks, meanface, weights)
│   └── meanfaces/                   # Precomputed meanface templates for NRM (300w / wflw / cofw / aflw / lapa)
├── weights/                         # Flat weights directory
│   ├── face_detection_yunet_2023mar.onnx
│   ├── pipnet_300w_celeba_r18.pth
│   └── mobilenetv3_large.pth
├── pipnet/                          # Core Python package
│   ├── config.py                    # ModelConfig & JSON loader
│   ├── detector.py                  # YuNetDetector (OpenCV FaceDetectorYN)
│   ├── predictor.py                 # End-to-end PIPNetPredictor (detect + align + infer + draw)
│   ├── models/                      # Backbones & build_model() factory
│   ├── utils.py / utils_gssl.py     # Losses, decoding, NME/FR/AUC metrics
│   └── dataset.py / dataset_gssl.py # Datasets & augmentations
├── scripts/                         # Unified CLI entrypoints
│   ├── demo.py                      # Image / Video / Camera inference
│   ├── eval.py                      # Benchmark evaluation
│   ├── train.py / train_gssl.py     # Supervised & GSSL training
│   └── preprocess.py / preprocess_gssl.py
├── assets/                          # Sample images & videos
└── outputs/                         # Runtime outputs (ignored by git)
```

## Quick Start (Demo)

```bash
# Install dependencies
pip install -r requirements.txt

# Image inference (save to file)
python scripts/demo.py -m 300w_celeba_r18 -i assets/images/2.jpg -o outputs/2_out.jpg

# Image inference (popup window)
python scripts/demo.py -m 300w_celeba_r18 -i assets/images/2.jpg

# Video inference
python scripts/demo.py -m 300w_celeba_r18 -i assets/videos/007.avi

# Live camera
python scripts/demo.py -m 300w_celeba_r18 -i camera
```

### Python API

```python
import cv2
from pipnet import PIPNetPredictor

predictor = PIPNetPredictor(model_name='300w_celeba_r18')
image = cv2.imread('assets/images/2.jpg')
results = predictor.predict(image)
vis = predictor.draw(image, results)
cv2.imwrite('outputs/2_out.jpg', vis)
```

## Training & Evaluation

Place datasets under `data/<DATASET_NAME>/` when training or evaluating, then run:

```bash
# Preprocess
python scripts/preprocess.py WFLW

# Supervised training
python scripts/train.py -m wflw_r18

# GSSL semi-supervised training
python scripts/train_gssl.py -m 300w_celeba_r18

# Evaluation
python scripts/eval.py -m wflw_r18 --labels test.txt --images images_test
```

## Citation

```bibtex
@article{JLS21,
  title={Pixel-in-Pixel Net: Towards Efficient Facial Landmark Detection in the Wild},
  author={Haibo Jin and Shengcai Liao and Ling Shao},
  journal={International Journal of Computer Vision},
  year={2021},
  month={Sep}
}
```
