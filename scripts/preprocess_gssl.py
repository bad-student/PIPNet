import json
import os
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def _crop_by_lms(image, lms, scale, target_size):
    img_h, img_w = image.shape[:2]
    xmin, ymin = float(np.min(lms[:, 0])), float(np.min(lms[:, 1]))
    xmax, ymax = float(np.max(lms[:, 0])), float(np.max(lms[:, 1]))
    bw, bh = xmax - xmin, ymax - ymin
    xmin = int(xmin - (scale - 1) / 2 * bw)
    ymin = int(ymin - (scale - 1) / 2 * bh)
    bw = int(bw * scale)
    bh = int(bh * scale)
    xmin = max(xmin, 0)
    ymin = max(ymin, 0)
    bw = min(bw, img_w - xmin - 1)
    bh = min(bh, img_h - ymin - 1)
    if bw <= 1 or bh <= 1:
        return None, None
    norm_lms = [[(x - xmin) / bw, (y - ymin) / bh] for x, y in lms]
    crop = cv2.resize(image[ymin:ymin + bh, xmin:xmin + bw, :], (target_size, target_size))
    return crop, norm_lms


def process_300w_pts(root_folder, folder_name, image_name, label_name, target_size):
    image_path = os.path.join(root_folder, folder_name, image_name)
    label_path = os.path.join(root_folder, folder_name, label_name)
    with open(label_path, 'r') as ff:
        anno = [x.strip().split() for x in ff.readlines()[3:-1]]
    lms = np.array([[int(float(x[0])), int(float(x[1]))] for x in anno], dtype=np.float64)
    image = cv2.imread(image_path)
    return _crop_by_lms(image, lms, scale=1.3, target_size=target_size)


def export_300w_for_gssl(root_folder, out_data_name, target_size):
    """Support both data/300W (Train/Test/Validation txt) and legacy data/data_300W (.pts)."""
    out_train_dir = os.path.join(root_folder, out_data_name, 'images_train')
    out_test_dir = os.path.join(root_folder, out_data_name, 'images_test_300W')
    os.makedirs(out_train_dir, exist_ok=True)
    os.makedirs(out_test_dir, exist_ok=True)

    txt_root = os.path.join(root_folder, '300W')
    if os.path.exists(os.path.join(txt_root, 'Train', '300W_train.txt')):
        for split_dir, txt_name, out_dir, out_txt in [
            ('Train', '300W_train.txt', out_train_dir, 'train_300W.txt'),
            ('Test', '300W_test.txt', out_test_dir, 'test_300W.txt'),
        ]:
            split_root = os.path.join(txt_root, split_dir)
            txt_path = os.path.join(split_root, txt_name)
            if not os.path.exists(txt_path):
                continue
            with open(txt_path, 'r') as f:
                lines = [l.strip() for l in f if l.strip()]
            records = []
            for idx, line in enumerate(lines):
                parts = line.split()
                image = cv2.imread(os.path.join(split_root, parts[0]))
                lms = np.array([float(x) for x in parts[1:]][14:], dtype=np.float64).reshape(68, 2)
                crop, norm_lms = _crop_by_lms(image, lms, scale=1.3, target_size=target_size)
                if crop is None:
                    continue
                name = f'300w_{split_dir.lower()}_{idx:05d}.jpg'
                cv2.imwrite(os.path.join(out_dir, name), crop)
                records.append((name, norm_lms))
            with open(os.path.join(root_folder, out_data_name, out_txt), 'w') as f:
                for name, norm_lms in records:
                    coords = ' '.join(f'{x} {y}' for x, y in norm_lms)
                    f.write(f'{name} {coords}\n')
            print(f'[GSSL] 300W {split_dir}: {len(records)} images -> {out_txt}')
        return

    legacy_root = os.path.join(root_folder, 'data_300W')
    if not os.path.exists(legacy_root):
        raise FileNotFoundError(f"Neither '{txt_root}' nor '{legacy_root}' found.")

    for folders, out_dir, out_txt in [
        (['afw', 'helen/trainset', 'lfpw/trainset'], out_train_dir, 'train_300W.txt'),
        (['helen/testset', 'lfpw/testset', 'ibug'], out_test_dir, 'test_300W.txt'),
    ]:
        annos = {}
        for folder in folders:
            all_files = sorted(os.listdir(os.path.join(legacy_root, folder)))
            image_files = [x for x in all_files if '.pts' not in x]
            label_files = [x for x in all_files if '.pts' in x]
            assert len(image_files) == len(label_files)
            for image_name, label_name in zip(image_files, label_files):
                crop, anno = process_300w_pts(legacy_root, folder, image_name, label_name, target_size)
                if crop is None:
                    continue
                crop_name = folder.replace('/', '_') + '_' + image_name
                cv2.imwrite(os.path.join(out_dir, crop_name), crop)
                annos[crop_name] = anno
        with open(os.path.join(root_folder, out_data_name, out_txt), 'w') as f:
            for crop_name, anno in annos.items():
                coords = ' '.join(f'{x} {y}' for x, y in anno)
                f.write(f'{crop_name} {coords}\n')
        print(f'[GSSL] data_300W -> {out_txt}: {len(annos)} images')


def process_wflw(root_folder, anno, target_size):
    image_name = anno[-1]
    image_path = os.path.join(root_folder, 'WFLW', 'WFLW_images', image_name)
    image = cv2.imread(image_path)
    image_height, image_width = image.shape[:2]
    lms = [float(x) for x in anno[:196]]
    lms_x = [min(max(x, 0), image_width) for x in lms[0::2]]
    lms_y = [min(max(y, 0), image_height) for y in lms[1::2]]
    lms = [v for pair in zip(lms_x, lms_y) for v in pair]
    bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = [float(x) for x in anno[196:200]]

    width = bbox_xmax - bbox_xmin
    height = bbox_ymax - bbox_ymin
    scale = 1.2
    bbox_xmin = max(bbox_xmin - width * (scale - 1) / 2, 0)
    bbox_ymin = max(bbox_ymin + height * (scale - 1) / 2, 0)
    bbox_xmax = min(bbox_xmax + width * (scale - 1) / 2, image_width - 1)
    bbox_ymax = min(bbox_ymax + height * (scale - 1) / 2, image_height - 1)
    width = bbox_xmax - bbox_xmin
    height = bbox_ymax - bbox_ymin
    image_crop = cv2.resize(
        image[int(bbox_ymin):int(bbox_ymax), int(bbox_xmin):int(bbox_xmax), :],
        (target_size, target_size),
    )

    lms = (np.array(lms) - np.array([bbox_xmin, bbox_ymin] * 98)) / np.array([width, height] * 98)
    lms = lms.tolist()
    return image_crop, list(zip(lms[0::2], lms[1::2]))


def process_celeba(image, bbox, target_size):
    image_height, image_width = image.shape[:2]
    xmin, ymin, xmax, ymax = bbox
    width = xmax - xmin + 1
    height = ymax - ymin + 1
    scale = 1.2
    xmin = max(xmin - width * (scale - 1) / 2, 0)
    ymin = max(ymin + height * (scale + 0.1 - 1) / 2, 0)
    xmax = min(xmax + width * (scale - 1) / 2, image_width - 1)
    ymax = min(ymax + height * (scale - 1) / 2, image_height - 1)
    if int(ymax) <= int(ymin) or int(xmax) <= int(xmin):
        return None
    return cv2.resize(image[int(ymin):int(ymax), int(xmin):int(xmax), :], (target_size, target_size))


def process_cofw_68(image, bbox, anno_xy, target_size):
    image_height, image_width = image.shape[:2]
    xmin, ymin, width, height = bbox
    xmax, ymax = xmin + width - 1, ymin + height - 1
    scale = 1.3
    xmin = max(xmin - width * (scale - 1) / 2, 0)
    ymin = max(ymin - height * (scale - 1) / 2, 0)
    xmax = min(xmax + width * (scale - 1) / 2, image_width - 1)
    ymax = min(ymax + height * (scale - 1) / 2, image_height - 1)
    anno_x = (anno_xy[:, 0] - xmin) / (xmax - xmin)
    anno_y = (anno_xy[:, 1] - ymin) / (ymax - ymin)
    anno = np.stack([anno_x, anno_y], axis=1).tolist()
    crop = cv2.resize(image[int(ymin):int(ymax), int(xmin):int(xmax), :], (target_size, target_size))
    return crop, anno


def gen_meanface(root_folder, data_name):
    with open(os.path.join(root_folder, data_name, 'train_300W.txt'), 'r') as f:
        annos = [[float(x) for x in line.strip().split()[1:]] for line in f if line.strip()]
    meanface = [str(x) for x in np.mean(np.array(annos), axis=0).tolist()]
    with open(os.path.join(root_folder, data_name, 'meanface.txt'), 'w') as f:
        f.write(' '.join(meanface))


def convert_wflw(root_folder, data_name):
    with open(os.path.join(root_folder, data_name, 'test_WFLW_98.txt'), 'r') as f:
        annos = [x.strip().split() for x in f if x.strip()]
    annos_new = []
    for anno in annos:
        row = [anno[0]]
        a = anno[1:]
        for i in range(17):
            row.extend([a[i * 4], a[i * 4 + 1]])
        row.extend([a[33 * 2], a[33 * 2 + 1]])
        for u, l in [(34, 41), (35, 40), (36, 39), (37, 38)]:
            row.extend([a[u * 2], str((float(a[u * 2 + 1]) + float(a[l * 2 + 1])) / 2)])
        for u, l in [(42, 50), (43, 49), (44, 48), (45, 47)]:
            row.extend([a[u * 2], str((float(a[u * 2 + 1]) + float(a[l * 2 + 1])) / 2)])
        row.extend([a[46 * 2], a[46 * 2 + 1]])
        for i in range(51, 60):
            row.extend([a[i * 2], a[i * 2 + 1]])
        for p0, p1, p2, p3, p4, p5, p6, p7 in [
            (60, 61, 62, 63, 64, 65, 66, 67),
            (68, 69, 70, 71, 72, 73, 74, 75),
        ]:
            row.extend([a[p0 * 2], a[p0 * 2 + 1]])
            for k1, k2 in [(p1, p2), (p3, p2)]:
                row.extend([
                    str(0.666 * float(a[k1 * 2]) + 0.333 * float(a[k2 * 2])),
                    str(0.666 * float(a[k1 * 2 + 1]) + 0.333 * float(a[k2 * 2 + 1])),
                ])
            row.extend([a[p4 * 2], a[p4 * 2 + 1]])
            for k1, k2 in [(p5, p6), (p7, p6)]:
                row.extend([
                    str(0.666 * float(a[k1 * 2]) + 0.333 * float(a[k2 * 2])),
                    str(0.666 * float(a[k1 * 2 + 1]) + 0.333 * float(a[k2 * 2 + 1])),
                ])
        for i in range(76, 96):
            row.extend([a[i * 2], a[i * 2 + 1]])
        annos_new.append(row)

    with open(os.path.join(root_folder, data_name, 'test_WFLW.txt'), 'w') as f:
        for row in annos_new:
            f.write(' '.join(row) + '\n')


def _export_optional_cofw_test(root_folder, data_name, target_size):
    cofw_mat = os.path.join(root_folder, 'COFW', 'COFW_test_color.mat')
    bbox_mat = os.path.join(root_folder, data_name, 'cofw68_test_bboxes.mat')
    anno_dir = os.path.join(root_folder, data_name, 'cofw68_test_annotations')
    if not (os.path.exists(cofw_mat) and os.path.exists(bbox_mat) and os.path.exists(anno_dir)):
        print('[GSSL] COFW-68 test files not found; skipping test_COFW.txt')
        return
    import hdf5storage
    out_dir = os.path.join(root_folder, data_name, 'images_test_COFW')
    os.makedirs(out_dir, exist_ok=True)
    images = hdf5storage.loadmat(cofw_mat)['IsT']
    bboxes = hdf5storage.loadmat(bbox_mat)['bboxes']
    with open(os.path.join(root_folder, data_name, 'test_COFW.txt'), 'w') as f:
        for i in range(images.shape[0]):
            image = images[i, 0]
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image[:, :, ::-1]
            anno = hdf5storage.loadmat(os.path.join(anno_dir, f'{i + 1}_points.mat'))['Points']
            crop, norm_anno = process_cofw_68(image, bboxes[i, :], anno, target_size)
            name = f'cofw_test_{i + 1:04d}.jpg'
            cv2.imwrite(os.path.join(out_dir, name), crop)
            coords = ' '.join(f'{x} {y}' for x, y in norm_anno)
            f.write(f'{name} {coords}\n')
    print(f'[GSSL] COFW-68 test: {images.shape[0]} images -> test_COFW.txt')


def process_wflw_coco(image, bbox_xywh, keypoints_98x3, target_size):
    """Crop WFLW face from COCO JSON bbox (already 1.2x around 98 lms) to ~1.3x to match 300W GSSL."""
    img_h, img_w = image.shape[:2]
    bx, by, bw, bh = bbox_xywh
    scale = 1.1
    xmin = max(bx - bw * (scale - 1) / 2, 0.0)
    ymin = max(by - bh * (scale - 1) / 2, 0.0)
    xmax = min(bx + bw + bw * (scale - 1) / 2, img_w - 1.0)
    ymax = min(by + bh + bh * (scale - 1) / 2, img_h - 1.0)
    w = xmax - xmin
    h = ymax - ymin
    if w <= 1 or h <= 1:
        return None, None
    crop = cv2.resize(image[int(ymin):int(ymax), int(xmin):int(xmax), :], (target_size, target_size))
    pts = np.array(keypoints_98x3, dtype=np.float64).reshape(98, 3)[:, :2]
    pts[:, 0] = (pts[:, 0] - xmin) / w
    pts[:, 1] = (pts[:, 1] - ymin) / h
    return crop, pts.tolist()


def _export_wflw_coco_split(root_folder, out_data_name, json_name, out_img_dir, out_txt_name, include_labels, target_size):
    json_path = os.path.join(root_folder, 'WFLW', 'annotations', json_name)
    if not os.path.exists(json_path):
        return False
    with open(json_path, 'r') as f:
        coco = json.load(f)
    id_to_file = {im['id']: im['file_name'] for im in coco['images']}
    img_root = os.path.join(root_folder, 'WFLW', 'images')
    os.makedirs(out_img_dir, exist_ok=True)

    prefix = 'wflw_train' if not include_labels else 'wflw_test'
    count = 0
    with open(os.path.join(root_folder, out_data_name, out_txt_name), 'w') as f:
        for ann in coco['annotations']:
            img_path = os.path.join(img_root, id_to_file[ann['image_id']])
            image = cv2.imread(img_path)
            if image is None:
                continue
            crop, norm_lms = process_wflw_coco(image, ann['bbox'], ann['keypoints'], target_size)
            if crop is None:
                continue
            count += 1
            name = f'{prefix}_{count:04d}.jpg'
            cv2.imwrite(os.path.join(out_img_dir, name), crop)
            if include_labels:
                coords = ' '.join(f'{x} {y}' for x, y in norm_lms)
                f.write(f'{name} {coords}\n')
            else:
                f.write(name + '\n')
    print(f'[GSSL] WFLW COCO ({json_name}): {count} faces -> {out_txt_name}')
    return True


def _export_optional_wflw_test(root_folder, data_name, target_size):
    out_dir = os.path.join(root_folder, data_name, 'images_test_WFLW')
    if _export_wflw_coco_split(
        root_folder, data_name, 'face_landmarks_wflw_test.json', out_dir, 'test_WFLW_98.txt', True, target_size
    ):
        convert_wflw(root_folder, data_name)
        return

    test_txt = os.path.join(root_folder, 'WFLW', 'WFLW_annotations', 'list_98pt_rect_attr_train_test', 'list_98pt_rect_attr_test.txt')
    if not os.path.exists(test_txt):
        print('[GSSL] WFLW test files not found; skipping test_WFLW.txt')
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(test_txt, 'r') as f:
        annos_test = [x.strip().split() for x in f if x.strip()]
    with open(os.path.join(root_folder, data_name, 'test_WFLW_98.txt'), 'w') as f:
        for count, anno_test in enumerate(annos_test, start=1):
            crop, anno = process_wflw(root_folder, anno_test, target_size)
            name = f'wflw_test_{count:04d}.jpg'
            cv2.imwrite(os.path.join(out_dir, name), crop)
            coords = ' '.join(f'{x} {y}' for x, y in anno)
            f.write(f'{name} {coords}\n')
    convert_wflw(root_folder, data_name)
    print(f'[GSSL] WFLW-68 test: {len(annos_test)} images -> test_WFLW.txt')


def gen_data(root_folder, data_name, target_size):
    out_train_dir = os.path.join(root_folder, data_name, 'images_train')
    os.makedirs(out_train_dir, exist_ok=True)

    if data_name == 'CELEBA':
        img_root = os.path.join(root_folder, 'CELEBA', 'img_celeba')
        bbox_file = os.path.join(root_folder, 'CELEBA', 'celeba_bboxes.txt')
        count = 0
        if os.path.exists(bbox_file):
            with open(bbox_file, 'r') as f:
                bboxes = [x.strip().split() for x in f if x.strip()]
            with open(os.path.join(root_folder, 'CELEBA', 'train.txt'), 'w') as f:
                for row in bboxes:
                    image_name = row[0]
                    image = cv2.imread(os.path.join(img_root, image_name))
                    if image is None:
                        continue
                    crop = process_celeba(image, [int(x) for x in row[1:5]], target_size)
                    if crop is None:
                        continue
                    cv2.imwrite(os.path.join(out_train_dir, image_name), crop)
                    f.write(image_name + '\n')
                    count += 1
        else:
            print('[GSSL] celeba_bboxes.txt not found; auto-detecting faces with YuNetDetector...')
            from pipnet.detector import YuNetDetector
            detector = YuNetDetector(str(PROJECT_ROOT / 'weights' / 'face_detection_yunet_2023mar.onnx'), score_threshold=0.7)
            img_files = sorted(
                x for x in os.listdir(img_root)
                if os.path.splitext(x)[1].lower() in {'.jpg', '.jpeg', '.png'}
            )
            with open(os.path.join(root_folder, 'CELEBA', 'train.txt'), 'w') as f:
                for idx, image_name in enumerate(img_files, start=1):
                    image = cv2.imread(os.path.join(img_root, image_name))
                    if image is None:
                        continue
                    dets, _ = detector.detect(image, thresh=0.7)
                    if not dets:
                        continue
                    best = max(dets, key=lambda d: d[4] * d[5])
                    bbox = [best[2], best[3], best[2] + best[4] - 1, best[3] + best[5] - 1]
                    crop = process_celeba(image, bbox, target_size)
                    if crop is None:
                        continue
                    cv2.imwrite(os.path.join(out_train_dir, image_name), crop)
                    f.write(image_name + '\n')
                    count += 1
                    if idx % 1000 == 0:
                        print(f'[CELEBA] scanned {idx}/{len(img_files)}, cropped={count}')
        print(f'[GSSL] CELEBA done: {count} cropped faces -> data/CELEBA/images_train & train.txt')

    elif data_name == 'data_300W_CELEBA':
        celeba_train_dir = os.path.join(root_folder, 'CELEBA', 'images_train')
        celeba_txt = os.path.join(root_folder, 'CELEBA', 'train.txt')
        if not (os.path.exists(celeba_train_dir) and os.path.exists(celeba_txt)):
            raise FileNotFoundError("Please run 'python scripts/preprocess_gssl.py CELEBA' first.")
        shutil.copytree(celeba_train_dir, out_train_dir, dirs_exist_ok=True)
        shutil.copy2(celeba_txt, os.path.join(root_folder, data_name, 'train_CELEBA.txt'))

        export_300w_for_gssl(root_folder, data_name, target_size)
        _export_optional_cofw_test(root_folder, data_name, target_size)
        _export_optional_wflw_test(root_folder, data_name, target_size)
        gen_meanface(root_folder, data_name)

    elif data_name == 'data_300W_WFLW':
        export_300w_for_gssl(root_folder, data_name, target_size)
        if not _export_wflw_coco_split(
            root_folder, data_name, 'face_landmarks_wflw_train.json', out_train_dir, 'train_WFLW.txt', False, target_size
        ):
            wflw_train_txt = os.path.join(root_folder, 'WFLW', 'WFLW_annotations', 'list_98pt_rect_attr_train_test', 'list_98pt_rect_attr_train.txt')
            if not os.path.exists(wflw_train_txt):
                raise FileNotFoundError("WFLW train annotations not found under data/WFLW/")
            with open(wflw_train_txt, 'r') as f:
                annos_train = [x.strip().split() for x in f if x.strip()]
            with open(os.path.join(root_folder, data_name, 'train_WFLW.txt'), 'w') as f:
                for count, anno_train in enumerate(annos_train, start=1):
                    crop, _ = process_wflw(root_folder, anno_train, target_size)
                    name = f'wflw_train_{count:04d}.jpg'
                    cv2.imwrite(os.path.join(out_train_dir, name), crop)
                    f.write(name + '\n')
            print(f'[GSSL] WFLW train: {len(annos_train)} images -> train_WFLW.txt')
        _export_optional_wflw_test(root_folder, data_name, target_size)
        gen_meanface(root_folder, data_name)

    elif data_name == 'data_300W_COFW_WFLW':
        export_300w_for_gssl(root_folder, data_name, target_size)

        import hdf5storage
        cofw_train = hdf5storage.loadmat(os.path.join(root_folder, 'COFW', 'COFW_train_color.mat'))
        images, bboxes, annos = cofw_train['IsTr'], cofw_train['bboxesTr'], cofw_train['phisTr']
        with open(os.path.join(root_folder, data_name, 'train_COFW.txt'), 'w') as f:
            for count in range(1, images.shape[0] + 1):
                image = images[count - 1, 0]
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if len(image.shape) == 2 else image[:, :, ::-1]
                anno_raw = annos[count - 1, :]
                anno_xy = np.stack([anno_raw[:29], anno_raw[29:58]], axis=1)
                crop, _ = process_cofw_68(image, bboxes[count - 1, :], anno_xy, target_size)
                name = f'cofw_train_{count:04d}.jpg'
                cv2.imwrite(os.path.join(out_train_dir, name), crop)
                f.write(name + '\n')
        print(f'[GSSL] COFW train: {images.shape[0]} images -> train_COFW.txt')
        _export_optional_cofw_test(root_folder, data_name, target_size)

        wflw_train_txt = os.path.join(root_folder, 'WFLW', 'WFLW_annotations', 'list_98pt_rect_attr_train_test', 'list_98pt_rect_attr_train.txt')
        with open(wflw_train_txt, 'r') as f:
            annos_train = [x.strip().split() for x in f if x.strip()]
        with open(os.path.join(root_folder, data_name, 'train_WFLW.txt'), 'w') as f:
            for count, anno_train in enumerate(annos_train, start=1):
                crop, _ = process_wflw(root_folder, anno_train, target_size)
                name = f'wflw_train_{count:04d}.jpg'
                cv2.imwrite(os.path.join(out_train_dir, name), crop)
                f.write(name + '\n')
        print(f'[GSSL] WFLW train: {len(annos_train)} images -> train_WFLW.txt')
        _export_optional_wflw_test(root_folder, data_name, target_size)
        gen_meanface(root_folder, data_name)
    else:
        raise ValueError(f"Unsupported GSSL data_name: '{data_name}'")


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python scripts/preprocess_gssl.py <CELEBA | data_300W_WFLW | data_300W_CELEBA | data_300W_COFW_WFLW>')
        sys.exit(0)
    data_root = str(PROJECT_ROOT / 'data')
    gen_data(data_root, sys.argv[1], 256)
