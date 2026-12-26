import argparse
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipnet import PIPNetPredictor, list_models

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def parse_args():
    parser = argparse.ArgumentParser(description='PIPNet + YuNet unified demo (image / video / camera)')
    parser.add_argument(
        '-m', '--model',
        default='300w_celeba_r18',
        help=f'Model preset name in configs/models.json (available: {", ".join(list_models())})',
    )
    parser.add_argument('-i', '--input', default='assets/images/2.jpg', help='Image path, video path, or "camera"')
    parser.add_argument('-o', '--output', default=None, help='Optional output image/video path (headless mode if set)')
    parser.add_argument('-w', '--weights', default=None, help='Override PIPNet weights path')
    parser.add_argument('--yunet', default=None, help='Override YuNet ONNX weights path')
    parser.add_argument('--thresh', type=float, default=None, help='Face detection score threshold')
    parser.add_argument('--box-scale', type=float, default=1.2, help='Face bbox expansion scale')
    parser.add_argument('--device', default=None, help='Force device, e.g. cpu or cuda:0')
    parser.add_argument('--max-frames', type=int, default=None, help='Optional max frames limit for video')
    return parser.parse_args()


def run_image(predictor: PIPNetPredictor, input_path: str, output_path: str = None, thresh: float = None):
    image = cv2.imread(input_path)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: '{input_path}'")

    t0 = time.time()
    results = predictor.predict(image, thresh=thresh)
    elapsed_ms = (time.time() - t0) * 1000
    vis = predictor.draw(image, results)
    print(f'[Image] {input_path} | faces={len(results)} | time={elapsed_ms:.1f} ms')

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(output_path, vis)
        print(f'Saved output to: {output_path}')
    else:
        cv2.imshow('PIPNet Demo', vis)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def run_video(
    predictor: PIPNetPredictor,
    source: str,
    output_path: str = None,
    thresh: float = None,
    max_frames: int = None,
):
    cap = cv2.VideoCapture(0 if source == 'camera' else source)
    if not cap.isOpened():
        raise RuntimeError(f"Error opening video stream or file: '{source}'")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if max_frames is not None and total_frames > 0:
        total_frames = min(total_frames, max_frames)

    writer = None
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    frames = 0
    faces_total = 0
    t_start = time.time()
    while cap.isOpened():
        if max_frames is not None and frames >= max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break

        results = predictor.predict(frame, thresh=thresh)
        faces_total += len(results)
        vis = predictor.draw(frame, results)

        frames += 1
        if writer is not None:
            writer.write(vis)
            if frames == 1 or frames % 10 == 0 or (total_frames > 0 and frames == total_frames):
                cur_fps = frames / max(time.time() - t_start, 1e-6)
                total_str = f'/{total_frames}' if total_frames > 0 else ''
                print(f'\r[Export] frame {frames}{total_str} ({cur_fps:.1f} FPS)', end='', flush=True)
        else:
            cv2.imshow('PIPNet Demo', vis)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    elapsed = max(time.time() - t_start, 1e-6)
    cap.release()
    if writer is not None:
        writer.release()
        print()
        print(f'Saved output video to: {output_path}')
    else:
        cv2.destroyAllWindows()

    print(f'[Video] {source} | frames={frames} | faces={faces_total} | avg_fps={frames / elapsed:.2f}')


def main():
    args = parse_args()
    is_image = args.input != 'camera' and Path(args.input).suffix.lower() in IMAGE_EXTS
    default_thresh = 0.6 if is_image else 0.75
    thresh = args.thresh if args.thresh is not None else default_thresh

    predictor = PIPNetPredictor(
        model_name=args.model,
        weights_path=args.weights,
        yunet_path=args.yunet,
        score_threshold=thresh,
        det_box_scale=args.box_scale,
        device=args.device,
    )

    if is_image:
        run_image(predictor, args.input, args.output, thresh=thresh)
    else:
        run_video(predictor, args.input, args.output, thresh=thresh, max_frames=args.max_frames)


if __name__ == '__main__':
    main()
