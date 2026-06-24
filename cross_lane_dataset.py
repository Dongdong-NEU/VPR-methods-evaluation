"""
Cross-lane test dataset for VPR-methods-evaluation.

Evaluates retrieval performance across different driving lanes.
Queries come from one lane, database from the opposite lane.

Data structure:
  base_folder/
    left/
      camera_1/
      camera_4/
    right/
      camera_1/
      camera_4/

Filename format: mapid_x_y_z_roll_pitch_yaw_timestamp_camera.png
Positive definition: horizontal_dist < threshold AND height_diff <= threshold
"""

import os
import numpy as np
import torch.utils.data as data
import torchvision.transforms as transforms
from PIL import Image
from typing import List, Tuple, Optional


def parse_filename(filepath: str) -> dict:
    """Parse 3D pose from filename.

    Filename format: mapid_x_y_z_roll_pitch_yaw_timestamp_camera_id.png
    Example: 1070648457_-0.067_-29.068_-11.639_0.017_0.006_0.418_1765522143.440449_camera_1.png

    The 'camera_1' token is split into ['camera', '1'] by underscore, so we
    detect the 'camera' prefix and merge the two parts.
    """
    basename = os.path.splitext(os.path.basename(filepath))[0]
    parts = basename.split("_")

    if len(parts) < 9:
        raise ValueError(f"Cannot parse filename (too few parts): {filepath}, parts={parts}")

    camera = f"{parts[8]}_{parts[9]}" if len(parts) > 9 else parts[8]

    return {
        "mapid": parts[0],
        "x": float(parts[1]),
        "y": float(parts[2]),
        "z": float(parts[3]),
        "roll": float(parts[4]),
        "pitch": float(parts[5]),
        "yaw": float(parts[6]),
        "timestamp": parts[7],
        "camera": camera,
    }


def compute_distance(pos1: dict, pos2: dict) -> Tuple[float, float]:
    """Compute horizontal distance and height difference between two poses."""
    dx = pos1["x"] - pos2["x"]
    dy = pos1["y"] - pos2["y"]
    dz = abs(pos1["z"] - pos2["z"])
    horizontal_dist = np.sqrt(dx**2 + dy**2)
    return horizontal_dist, dz


class ParkingEvalTransform:
    """Deterministic eval transform for parking camera images.

    Pipeline: Resize -> CenterCrop -> Scale -> ToTensor -> Normalize
    """

    def __init__(
        self,
        target_size=(1920, 1080),
        crop_top=0,
        crop_height=800,
        crop_width=960,
        final_scale=1.0,
    ):
        self.target_size = target_size  # (width, height)
        self.crop_top = crop_top
        self.crop_height = crop_height
        self.crop_width = crop_width
        self.final_scale = final_scale

        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, img):
        if img.size != self.target_size:
            img = img.resize(self.target_size, Image.BILINEAR)

        width, height = img.size
        left = (width - self.crop_width) // 2
        top = self.crop_top
        right = left + self.crop_width
        bottom = top + self.crop_height

        if bottom > height:
            raise ValueError(f"Crop exceeds image bounds: bottom={bottom} > height={height}")

        img = img.crop((left, top, right, bottom))

        if self.final_scale != 1.0:
            new_w = int(self.crop_width * self.final_scale)
            new_h = int(self.crop_height * self.final_scale)
            img = img.resize((new_w, new_h), Image.BILINEAR)

        return self.to_tensor(img)


class CrossLaneTestDataset(data.Dataset):
    """Cross-lane test dataset.

    Interface-compatible with TestDataset: exposes num_database, num_queries,
    __getitem__(index) -> (tensor, index), get_positives() -> list[np.ndarray].
    """

    def __init__(
        self,
        dataset_folder: str,
        camera: str = "camera_1",
        query_lane: str = "left",
        horizontal_threshold: float = 6.0,
        height_threshold: float = 1.0,
        transform=None,
        image_size=None,
    ):
        """
        Parameters
        ----------
        dataset_folder : root dir containing left/ and right/ subdirectories
        camera : "camera_1" or "camera_4"
        query_lane : which lane serves as queries ("left" or "right")
        horizontal_threshold : positive matching threshold in meters (horizontal)
        height_threshold : positive matching threshold in meters (vertical)
        transform : custom image transform (e.g. ParkingEvalTransform). If None,
                    uses default ToTensor + Normalize + optional Resize.
        image_size : optional resize dimensions (used only when transform is None)
        """
        super().__init__()

        self.dataset_folder = dataset_folder
        self.camera = camera
        self.query_lane = query_lane
        self.database_lane = "right" if query_lane == "left" else "left"
        self.horizontal_threshold = horizontal_threshold
        self.height_threshold = height_threshold

        queries_folder = os.path.join(dataset_folder, query_lane, camera)
        database_folder = os.path.join(dataset_folder, self.database_lane, camera)

        self.database_paths = self._read_image_paths(database_folder)
        self.queries_paths = self._read_image_paths(queries_folder)

        if len(self.database_paths) == 0:
            raise FileNotFoundError(f"No images found in database folder: {database_folder}")
        if len(self.queries_paths) == 0:
            raise FileNotFoundError(f"No images found in queries folder: {queries_folder}")

        self.images_paths = list(self.database_paths) + list(self.queries_paths)
        self.num_database = len(self.database_paths)
        self.num_queries = len(self.queries_paths)

        self.queries_positions = [parse_filename(p) for p in self.queries_paths]
        self.database_positions = [parse_filename(p) for p in self.database_paths]
        self.positives_per_query = self._compute_positives()

        map_id = os.path.basename(os.path.normpath(dataset_folder))
        self.dataset_name = f"CrossLane_{map_id}_{camera}"

        if transform is not None:
            self.transform = transform
        else:
            tfms = [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
            if image_size:
                tfms.append(transforms.Resize(size=image_size, antialias=True))
            self.transform = transforms.Compose(tfms)

        self._print_stats()

    @staticmethod
    def _read_image_paths(folder: str) -> List[str]:
        if not os.path.exists(folder):
            raise FileNotFoundError(f"Folder does not exist: {folder}")
        valid_ext = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        return sorted(
            os.path.join(folder, f)
            for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in valid_ext
        )

    def _compute_positives(self) -> List[np.ndarray]:
        positives_per_query = []
        for q_pos in self.queries_positions:
            positives = []
            for db_idx, db_pos in enumerate(self.database_positions):
                h_dist, z_diff = compute_distance(q_pos, db_pos)
                if h_dist < self.horizontal_threshold and z_diff <= self.height_threshold:
                    positives.append(db_idx)
            positives_per_query.append(np.array(positives))
        return positives_per_query

    def _print_stats(self):
        queries_with_pos = sum(1 for p in self.positives_per_query if len(p) > 0)
        avg_pos = np.mean([len(p) for p in self.positives_per_query]) if self.num_queries > 0 else 0
        print(f"\n=== {self.dataset_name} ===")
        print(f"  Queries: {self.num_queries} (from {self.query_lane})")
        print(f"  Database: {self.num_database} (from {self.database_lane})")
        print(f"  Queries with positives: {queries_with_pos}/{self.num_queries} "
              f"({queries_with_pos / self.num_queries * 100:.1f}%)")
        print(f"  Avg positives per query: {avg_pos:.2f}")
        print(f"  Thresholds: horizontal<{self.horizontal_threshold}m, height<={self.height_threshold}m")

    def __getitem__(self, index):
        pil_img = Image.open(self.images_paths[index]).convert("RGB")
        return self.transform(pil_img), index

    def __len__(self):
        return len(self.images_paths)

    def __repr__(self):
        return f"< {self.dataset_name} - #q: {self.num_queries}; #db: {self.num_database} >"

    def get_positives(self):
        return self.positives_per_query


def create_cross_lane_datasets(
    dataset_folder: str,
    camera: str = "all",
    horizontal_threshold: float = 6.0,
    height_threshold: float = 1.0,
    transform=None,
    image_size=None,
) -> List[CrossLaneTestDataset]:
    """Factory: create one or two CrossLaneTestDataset instances.

    Parameters
    ----------
    camera : "camera_1", "camera_4", or "all" (both)

    Returns
    -------
    List of (dataset_name, dataset) tuples.
    """
    cameras = ["camera_1", "camera_4"] if camera == "all" else [camera]
    datasets = []
    for cam in cameras:
        ds = CrossLaneTestDataset(
            dataset_folder=dataset_folder,
            camera=cam,
            query_lane="left",
            horizontal_threshold=horizontal_threshold,
            height_threshold=height_threshold,
            transform=transform,
            image_size=image_size,
        )
        datasets.append(ds)
    return datasets
