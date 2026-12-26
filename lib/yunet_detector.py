import os
import cv2
import numpy as np


class YuNetDetector:
    """Face detector wrapper based on OpenCV YuNet (cv2.FaceDetectorYN)."""

    def __init__(
        self,
        model_path='weights/face_detection_yunet_2023mar.onnx',
        score_threshold=0.6,
        nms_threshold=0.3,
        top_k=5000,
        backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
        target_id=cv2.dnn.DNN_TARGET_CPU,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"YuNet model not found at '{model_path}'. "
                "Please download 'face_detection_yunet_2023mar.onnx' from OpenCV Zoo "
                "and place it at that path."
            )
        if not hasattr(cv2, 'FaceDetectorYN'):
            raise RuntimeError(
                "Current OpenCV version does not provide cv2.FaceDetectorYN. "
                "Please upgrade opencv-python to >= 4.8.0."
            )

        self.name = 'YuNetDetector'
        self.model_path = model_path
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k
        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config='',
            input_size=(320, 320),
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k,
            backend_id=backend_id,
            target_id=target_id,
        )

    def detect(self, image, thresh=None, im_scale=None):
        """Detect faces and return list of ['face', score, xmin, ymin, width, height]."""
        height, width = image.shape[:2]
        if im_scale is None:
            max_side = max(height, width)
            im_scale = 640.0 / max_side if max_side > 640 else 1.0

        if im_scale != 1.0:
            image_scale = cv2.resize(
                image,
                None,
                None,
                fx=im_scale,
                fy=im_scale,
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            image_scale = image

        scale_h, scale_w = image_scale.shape[:2]
        self.detector.setInputSize((scale_w, scale_h))

        score_thresh = self.score_threshold if thresh is None else thresh
        if hasattr(self.detector, 'setScoreThreshold'):
            self.detector.setScoreThreshold(score_thresh)

        _, faces = self.detector.detect(image_scale)
        detections = []
        if faces is not None:
            for face in faces:
                score = float(face[14])
                if score < score_thresh:
                    continue
                xmin = int(round(face[0] / im_scale))
                ymin = int(round(face[1] / im_scale))
                box_w = int(round(face[2] / im_scale))
                box_h = int(round(face[3] / im_scale))
                detections.append(['face', score, xmin, ymin, box_w, box_h])

        return detections, im_scale
