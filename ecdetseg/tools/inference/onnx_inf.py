"""
EdgeCrafter: Compact ViTs for Edge Dense Prediction via Task-Specialized Distillation
Copyright (c) 2026 The EdgeCrafter Authors. All Rights Reserved.
"""

import concurrent.futures
import os
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision.transforms as T
from PIL import Image

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from engine.core.yaml_utils import load_config
from engine.data.dataset.coco_dataset import mscoco_label2name_remap80
from engine.edgecrafter.hierarchy import (
    display_names_from_yaml_cfg,
    format_hierarchical_caption,
    known_species_thresh_from_yaml_cfg,
    species_agrees_with_family_name,
    species_to_family_name_map_from_yaml_cfg,
)
from engine.edgecrafter.openset import DEFAULT_KNOWN_SPECIES_THRESH
from engine.edgecrafter.postprocessor import deploy_layout_from_names, unpack_named_deploy_outputs
from vis_paths import (
    IMAGE_EXTS,
    assert_output_outside_input,
    collect_image_paths,
    require_output_for_directory,
    resolve_image_output_path,
    resolve_video_output_path,
)


@dataclass
class Result:
    label: int
    score: float
    box: np.ndarray
    mask: np.ndarray = None
    family_label: int = None
    family_score: float = None
    species_name: str = None
    family_name: str = None
    leaf_classes: tuple = ()
    fallback_species: tuple = ()
    known_species_thresh: float = None
    species_to_family_name: dict = None


COCO_COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (0, 255, 128),
    (128, 255, 0), (255, 128, 128), (128, 255, 128), (128, 128, 255), (255, 255, 128),
    (255, 128, 255), (128, 255, 255), (192, 0, 0), (0, 192, 0), (0, 0, 192),
    (192, 192, 0), (192, 0, 192), (0, 192, 192), (255, 192, 0), (255, 0, 192),
    (0, 255, 192), (192, 255, 0), (255, 192, 128), (192, 255, 128), (128, 192, 255),
    (255, 128, 192), (128, 255, 192), (192, 128, 255), (255, 192, 192), (192, 255, 192),
    (192, 192, 255), (255, 255, 192), (255, 192, 255), (192, 255, 255), (64, 0, 0),
    (0, 64, 0), (0, 0, 64), (64, 64, 0), (64, 0, 64), (0, 64, 64), (128, 64, 0),
    (128, 0, 64), (0, 128, 64), (64, 128, 0), (128, 64, 128), (64, 128, 128), (128, 128, 64),
    (192, 64, 0), (192, 0, 64), (0, 192, 64), (64, 192, 0), (192, 64, 192), (64, 192, 192),
    (192, 192, 64), (255, 64, 0), (255, 0, 64), (0, 255, 64), (64, 255, 0),
    (255, 64, 128), (64, 255, 128), (128, 64, 255), (255, 128, 64), (128, 255, 64),
    (64, 128, 255), (192, 64, 128), (192, 128, 64), (64, 192, 128), (128, 192, 64),
    (64, 128, 192), (128, 64, 192), (192, 128, 192), (128, 192, 192), (192, 192, 128),
]

_BOUNDARY_KERNEL_CACHE: dict[int, np.ndarray] = {}


def get_class_color(label: int):
    return COCO_COLORS[label % len(COCO_COLORS)]


def get_draw_params(image_shape: tuple[int, int, int]):
    height, width = image_shape[:2]
    min_side = max(1, min(height, width))
    base = min_side / 640.0
    font_scale = max(0.9, 0.95 * base)
    text_thickness = max(2, int(round(1.6 * base)))
    box_thickness = max(2, int(round(2.0 * base)))
    boundary_thickness = max(2, int(round(2.0 * base)))
    return font_scale, text_thickness, box_thickness, boundary_thickness


def draw_white_boundary_fast(image: np.ndarray, mask: np.ndarray, thickness: int = 2):
    mask_u8 = mask.astype(np.uint8)
    if not np.any(mask_u8):
        return

    k = max(1, int(thickness))
    kernel = _BOUNDARY_KERNEL_CACHE.get(k)
    if kernel is None:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        _BOUNDARY_KERNEL_CACHE[k] = kernel
    edge = cv2.morphologyEx(mask_u8, cv2.MORPH_GRADIENT, kernel)
    image[edge > 0] = (255, 255, 255)


def draw_to_numpy(image: Image.Image, results: list[Result], alpha: float = 0.5):
    im_np = np.array(image, copy=True)
    font_scale, text_thickness, box_thickness, boundary_thickness = get_draw_params(im_np.shape)
    font = cv2.FONT_HERSHEY_SIMPLEX

    if results and alpha > 0:
        overlay = im_np.copy()
        any_mask = False
        merged_mask = np.zeros(im_np.shape[:2], dtype=np.uint8)
        for res in results:
            if res.mask is None:
                continue
            mask_bool = res.mask.astype(bool, copy=False)
            if not np.any(mask_bool):
                continue
            any_mask = True
            color_rgb = get_class_color(res.label)
            overlay[mask_bool] = color_rgb
            merged_mask[mask_bool] = 1

        if any_mask:
            im_np = cv2.addWeighted(im_np, 1.0 - alpha, overlay, alpha, 0)
            draw_white_boundary_fast(im_np, merged_mask, thickness=boundary_thickness)

    for res in results:
        color_rgb = get_class_color(res.label)
        x1, y1, x2, y2 = res.box.astype(int)
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(im_np.shape[1] - 1, x2)
        y2 = min(im_np.shape[0] - 1, y2)

        cv2.rectangle(im_np, (x1, y1), (x2, y2), color_rgb, box_thickness)
        species = res.species_name or mscoco_label2name_remap80.get(res.label, str(res.label))
        if res.family_name or res.family_label is not None:
            family = res.family_name or str(res.family_label)
            text = format_hierarchical_caption(
                family,
                res.family_score,
                species,
                res.score,
                res.leaf_classes,
                fallback_species=res.fallback_species,
                known_species_thresh=res.known_species_thresh,
                species_agrees_with_coarse=species_agrees_with_family_name(
                    species, family, res.species_to_family_name
                ),
            )
        else:
            text = f"{species} {res.score:.2f}"
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)

        text_x = x1
        text_y = max(th + baseline + 2, y1)
        cv2.rectangle(
            im_np,
            (text_x, text_y - th - baseline - 4),
            (text_x + tw + 4, text_y + 2),
            color_rgb,
            -1,
        )
        cv2.putText(
            im_np,
            text,
            (text_x + 2, text_y - baseline - 1),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )

    return im_np


def draw(image: Image.Image, results: list[Result], alpha: float = 0.4):
    return Image.fromarray(draw_to_numpy(image, results, alpha=alpha).astype(np.uint8))


class ECOnnxInferencer:
    def __init__(
        self,
        session,
        task,
        size,
        thresh,
        species_names=None,
        family_names=None,
        leaf_classes=None,
        fallback_species=None,
        known_species_thresh=None,
        species_to_family_name=None,
    ):
        self.session = session
        self.task = task
        self.size = size
        self.thresh = thresh
        self.species_names = species_names or {}
        self.family_names = family_names or {}
        self.leaf_classes = tuple(leaf_classes or ())
        self.fallback_species = tuple(fallback_species or ())
        self.known_species_thresh = known_species_thresh
        self.species_to_family_name = species_to_family_name or {}
        self.output_names = [o.name for o in session.get_outputs()]
        self.transforms = self._build_transforms()

    def _build_transforms(self):
        return T.Compose([
            T.Resize(self.size),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def infer_batch(self, images: list[Image.Image]):
        batch_results: list[list[Result]] = []
        for img in images:
            w, h = img.size
            orig_size = np.array([[w, h]], dtype=np.int64)
            tensor = self.transforms(img).unsqueeze(0).numpy()

            values = self.session.run(
                output_names=None,
                input_feed={
                    "images": tensor,
                    "orig_target_sizes": orig_size,
                },
            )
            outputs, _has_family, has_masks = unpack_named_deploy_outputs(values, self.output_names)

            if self.task not in ("segmentation", "detection"):
                raise ValueError(f"Unsupported task: {self.task}")
            if self.task == "segmentation" and not has_masks:
                raise ValueError("Segmentation model did not return masks")

            labels = outputs["labels"]
            boxes = outputs["boxes"]
            scores = outputs["scores"]
            family_labels = outputs.get("family_labels")
            family_scores = outputs.get("family_scores")
            masks = outputs.get("masks")

            # Keep the box if either the species or the family score is high.
            keep_scores = scores[0]
            if family_scores is not None:
                keep_scores = np.maximum(keep_scores, family_scores[0])
            keep = keep_scores > self.thresh
            lbls = labels[0][keep]
            bxs = boxes[0][keep]
            scs = scores[0][keep]
            fam_lbls = family_labels[0][keep] if family_labels is not None else None
            fam_scs = family_scores[0][keep] if family_scores is not None else None

            results: list[Result] = []
            if masks is not None:
                msks = torch.from_numpy(masks[0]).unsqueeze(0)
                msks = torch.nn.functional.interpolate(
                    msks,
                    size=(h, w),
                    mode="bilinear",
                    align_corners=False,
                )[0]
                msks = msks > 0.0
                msks = msks[keep]

                for j in range(len(lbls)):
                    fl = int(fam_lbls[j].item()) if fam_lbls is not None else None
                    results.append(
                        Result(
                            label=int(lbls[j].item()),
                            score=float(scs[j].item()),
                            box=bxs[j],
                            mask=msks[j].cpu().numpy(),
                            family_label=fl,
                            family_score=float(fam_scs[j].item()) if fam_scs is not None else None,
                            species_name=self.species_names.get(int(lbls[j].item())),
                            family_name=self.family_names.get(fl) if fl is not None else None,
                            leaf_classes=self.leaf_classes,
                        fallback_species=self.fallback_species,
                        known_species_thresh=self.known_species_thresh,
                        species_to_family_name=self.species_to_family_name,
                        )
                    )
            else:
                for j in range(len(lbls)):
                    fl = int(fam_lbls[j].item()) if fam_lbls is not None else None
                    results.append(
                        Result(
                            label=int(lbls[j].item()),
                            score=float(scs[j].item()),
                            box=bxs[j],
                            family_label=fl,
                            family_score=float(fam_scs[j].item()) if fam_scs is not None else None,
                            species_name=self.species_names.get(int(lbls[j].item())),
                            family_name=self.family_names.get(fl) if fl is not None else None,
                            leaf_classes=self.leaf_classes,
                        fallback_species=self.fallback_species,
                        known_species_thresh=self.known_species_thresh,
                        species_to_family_name=self.species_to_family_name,
                        )
                    )

            batch_results.append(results)
        return batch_results

    def infer(self, image: Image.Image):
        return self.infer_batch([image])[0]


class VideoReader(threading.Thread):
    def __init__(self, cap, queue_size=32):
        super().__init__()
        self.cap = cap
        self.q = queue.Queue(maxsize=queue_size)
        self.stopped = False
        self.daemon = True

    def run(self):
        while not self.stopped:
            ret, frame = self.cap.read()
            if not ret:
                self.q.put(None)
                break
            self.q.put(frame)

    def read(self):
        return self.q.get()

    def stop(self):
        self.stopped = True
        while not self.q.empty():
            self.q.get()


def process_image(inferencer: ECOnnxInferencer, path: Path, output_path: Path):
    image = Image.open(path).convert("RGB")
    results = inferencer.infer(image)
    image = draw(image, results)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=95, subsampling=0)
    print(f"Saved result to {output_path}")
    print(f"Detected {len(results)} instances")


def process_image_dir(inferencer: ECOnnxInferencer, dir_path: Path, output_dir: Path):
    output_dir = Path(output_dir)
    assert_output_outside_input(dir_path, output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_paths = collect_image_paths(dir_path)
    if not image_paths:
        raise ValueError(f"No image files found in directory: {dir_path}")

    print(f"Found {len(image_paths)} images in {dir_path}")
    for idx, img_path in enumerate(image_paths, start=1):
        rel = img_path.relative_to(dir_path)
        print(f"[{idx}/{len(image_paths)}] Processing {rel}")
        out_path = resolve_image_output_path(img_path, output_dir, input_root=dir_path)
        process_image(inferencer, img_path, out_path)


def process_video(
    inferencer: ECOnnxInferencer,
    path: Path,
    batch_size: int = 8,
    num_workers: int = 4,
    output: Path | None = None,
):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")

    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = resolve_video_output_path(path, output, default_suffix="_onnx_inference")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to create output video writer: {output_path}")

    reader = VideoReader(cap)
    reader.start()

    executor = concurrent.futures.ThreadPoolExecutor(max_workers=num_workers)
    futures_queue = queue.Queue(maxsize=max(32, num_workers * 4))

    def process_and_draw(pil_img: Image.Image, results: list[Result]):
        res_np = draw_to_numpy(pil_img, results)
        return cv2.cvtColor(res_np, cv2.COLOR_RGB2BGR)

    frame_count = 0
    writer_error: dict[str, Exception | None] = {"exc": None}

    def writer_worker():
        nonlocal frame_count
        try:
            while True:
                future = futures_queue.get()
                if future is None:
                    break
                frame_out = future.result()
                out.write(frame_out)
                frame_count += 1
                if frame_count % 10 == 0:
                    print(f"Processed {frame_count}/{total_frame} frames")
        except Exception as exc:  # noqa: BLE001
            writer_error["exc"] = exc

    writer_thread = threading.Thread(target=writer_worker, daemon=True)
    writer_thread.start()

    buffer_pil: list[Image.Image] = []

    try:
        while True:
            if writer_error["exc"] is not None:
                raise writer_error["exc"]

            frame = reader.read()
            if frame is None:
                break

            buffer_pil.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))

            if len(buffer_pil) == batch_size:
                results_batch = inferencer.infer_batch(buffer_pil)
                for pil_img, results in zip(buffer_pil, results_batch):
                    future = executor.submit(process_and_draw, pil_img, results)
                    futures_queue.put(future)
                buffer_pil = []

        if buffer_pil:
            results_batch = inferencer.infer_batch(buffer_pil)
            for pil_img, results in zip(buffer_pil, results_batch):
                future = executor.submit(process_and_draw, pil_img, results)
                futures_queue.put(future)
    finally:
        reader.stop()
        futures_queue.put(None)
        writer_thread.join()
        executor.shutdown()
        cap.release()
        out.release()

    if writer_error["exc"] is not None:
        raise writer_error["exc"]

    print(f"Saved video result to {output_path}")


def main(args):
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
    sess_options = ort.SessionOptions()
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(args.onnx, sess_options, providers=providers)
    output_names = [o.name for o in session.get_outputs()]
    _, has_family, has_masks = deploy_layout_from_names(output_names)
    task = "segmentation" if has_masks else "detection"

    print(f"Using device: {args.device}")
    print(f"ONNX Runtime device: {ort.get_device()}")
    print(f"ONNX outputs ({len(output_names)}): {', '.join(output_names)}")

    input_shape = session.get_inputs()[0].shape
    if isinstance(input_shape[2], int):
        img_size = (input_shape[2], input_shape[3])
    else:
        img_size = (640, 640)
    print(f"Model input size: {img_size}")

    species_names, family_names, leaf_classes, fallback_species = {}, {}, (), ()
    species_to_family_name = {}
    yaml_thresh = None
    if args.config:
        yaml_cfg = load_config(args.config)
        species_names, family_names, leaf_classes, fallback_species = display_names_from_yaml_cfg(
            yaml_cfg, args.config
        )
        species_to_family_name = species_to_family_name_map_from_yaml_cfg(yaml_cfg, args.config)
        yaml_thresh = known_species_thresh_from_yaml_cfg(yaml_cfg)
        if fallback_species and yaml_thresh is None:
            yaml_thresh = DEFAULT_KNOWN_SPECIES_THRESH
    elif has_family:
        print(
            "Warning: hierarchical ONNX outputs found but --config was not given; "
            "labels will be numeric. Pass the same YAML used at export, e.g. "
            "-c configs/ecdet/ecdet_s_hierarchical.yml"
        )

    inferencer = ECOnnxInferencer(
        session=session,
        task=task,
        size=img_size,
        thresh=args.thresh,
        species_names=species_names,
        family_names=family_names,
        leaf_classes=leaf_classes,
        fallback_species=fallback_species,
        known_species_thresh=args.known_species_thresh if args.known_species_thresh is not None else yaml_thresh,
        species_to_family_name=species_to_family_name,
    )

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    output = Path(args.output) if args.output else None
    if input_path.is_dir():
        output_dir = require_output_for_directory(input_path, output, flag="--output")
        process_image_dir(inferencer, input_path, output_dir)
    elif input_path.suffix.lower() in IMAGE_EXTS:
        process_image(
            inferencer,
            input_path,
            resolve_image_output_path(input_path, output, default_suffix="_onnx_inference"),
        )
    else:
        process_video(
            inferencer,
            input_path,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            output=output,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="EdgeCrafter ONNX Inference")
    parser.add_argument("--onnx", "-o", required=True, help="Path to ONNX model file")
    parser.add_argument("--input", "-i", required=True, help="Image path, image directory path, or video path")
    parser.add_argument(
        "--output",
        default=None,
        help="Output file or directory for visualizations. Required when -i is a folder of images; "
             "subfolder structure is preserved and original filenames are kept. "
             "For a single image or video, may be a file path or a directory. "
             "If omitted for a single file, a *_onnx_inference copy is written beside the source. "
             "(-o is reserved for --onnx.)",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="YAML config used at export (species/coarse names and leaf_classes). Official COCO models can omit this.",
    )
    parser.add_argument("--device", "-d", default="cuda", choices=["cuda", "cpu"], help="Device to run inference on")
    parser.add_argument("--thresh", type=float, default=0.4, help="Box display threshold on max(species, coarse) score")
    parser.add_argument(
        "--known-species-thresh",
        type=float,
        default=None,
        help="Display-only known-species acceptance threshold (default: yaml known_species_thresh, usually 0.5). "
             "Tune on val. Lowering this cannot recover a species already remapped to the fallback class by the postprocessor; re-export after changing the yaml key to do that.",
    )
    parser.add_argument("-b", "--batch-size", type=int, default=8, help="Batch size for ONNX video inference")
    parser.add_argument("--num-workers", type=int, default=4, help="Thread workers for video draw/write")

    main(parser.parse_args())
