import os
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm
import torch
import torchvision.transforms as tfm

IMG_HW = 512
SPACE = 30


def _get_font(size):
    try:
        return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _shorten_filename(path, max_len=45):
    basename = os.path.splitext(os.path.basename(path))[0]
    if len(basename) <= max_len:
        return basename
    return basename[:max_len - 3] + "..."


def _draw_multiline_header(n_cols, lines_per_col):
    """Draw a multi-line header image.

    Parameters
    ----------
    n_cols : int
    lines_per_col : list[list[(text, font, color)]]
        For each column, a list of (text, font, fill_color) tuples.
    """
    line_h = 28
    padding = 6
    max_lines = max(len(lines) for lines in lines_per_col)
    header_h = max_lines * line_h + padding * 2
    width = n_cols * IMG_HW + max(0, n_cols - 1) * SPACE

    img = Image.new("RGB", (width, header_h), (255, 255, 255))
    d = ImageDraw.Draw(img)

    for col_idx, lines in enumerate(lines_per_col):
        x_center = (IMG_HW + SPACE) * col_idx + IMG_HW // 2
        for row_idx, (text, font, color) in enumerate(lines):
            bbox = d.textbbox((0, 0), text, font=font)
            tw = bbox[2] - bbox[0]
            x = max((IMG_HW + SPACE) * col_idx + 4, x_center - tw // 2)
            y = padding + row_idx * line_h
            d.text((x, y), text, fill=color, font=font)

    return img


def draw_box(img, c=(0, 1, 0), thickness=16):
    assert isinstance(img, Image.Image)
    img = tfm.ToTensor()(img)
    c = torch.tensor(c).type(torch.float).reshape(3, 1, 1)
    img[..., :thickness, :] = c
    img[..., -thickness:, :] = c
    img[..., :, -thickness:] = c
    img[..., :, :thickness] = c
    return tfm.ToPILImage()(img)


def build_prediction_image(images_paths, preds_correct, distances=None, xy_distances=None):
    """Build a row of images with multi-line labels.

    Parameters
    ----------
    images_paths : list[str], first is query, rest are predictions
    preds_correct : list[bool|None], None for query, True/False for preds
    distances : list[float] or None, L2 descriptor distances
    xy_distances : list[float] or None, physical XY distances in meters
    """
    assert len(images_paths) == len(preds_correct)

    title_font = _get_font(26)
    info_font = _get_font(18)
    black = (0, 0, 0)
    gray = (100, 100, 100)
    green = (0, 140, 0)
    red = (200, 0, 0)

    lines_per_col = []

    for col_idx in range(len(images_paths)):
        lines = []
        if col_idx == 0:
            lines.append(("Query", title_font, black))
            lines.append((_shorten_filename(images_paths[0]), info_font, gray))
        else:
            pred_idx = col_idx - 1
            is_correct = preds_correct[col_idx]
            if is_correct is None:
                label = f"Pred{pred_idx}"
                color = black
            elif is_correct:
                label = f"Pred{pred_idx} ✓"
                color = green
            else:
                label = f"Pred{pred_idx} ✗"
                color = red
            lines.append((label, title_font, color))
            lines.append((_shorten_filename(images_paths[col_idx]), info_font, gray))

            dist_parts = []
            if distances is not None and pred_idx < len(distances):
                dist_parts.append(f"L2={distances[pred_idx]:.3f}")
            if xy_distances is not None and pred_idx < len(xy_distances):
                dist_parts.append(f"XY={xy_distances[pred_idx]:.2f}m")
            if dist_parts:
                lines.append(("  ".join(dist_parts), info_font, gray))

        lines_per_col.append(lines)

    images = [Image.open(path).convert("RGB") for path in images_paths]
    for img_idx, (img, is_correct) in enumerate(zip(images, preds_correct)):
        if is_correct is None:
            continue
        color = (0, 1, 0) if is_correct else (1, 0, 0)
        img = draw_box(img, color)
        images[img_idx] = img

    resized_images = [ImageOps.pad(img, (IMG_HW, IMG_HW), color=(255, 255, 255)) for img in images]

    total_w = len(resized_images) * IMG_HW + max(0, len(resized_images) - 1) * SPACE
    concat_image = Image.new("RGB", (total_w, IMG_HW), (255, 255, 255))
    x = 0
    for img in resized_images:
        concat_image.paste(img, (x, 0))
        x += IMG_HW + SPACE

    try:
        header = _draw_multiline_header(len(images_paths), lines_per_col)
        final_image = Image.fromarray(
            np.concatenate((np.array(header), np.array(concat_image)), axis=0)
        )
    except OSError:
        final_image = concat_image

    return final_image


def save_file_with_paths(query_path, preds_paths, positives_paths, output_path,
                         use_labels=True, distances=None, xy_distances=None):
    file_content = []
    file_content.append("Query path:")
    file_content.append(query_path + "\n")
    file_content.append("Predictions paths:")
    for i, path in enumerate(preds_paths):
        extras = []
        if distances is not None and i < len(distances):
            extras.append(f"L2={distances[i]:.4f}")
        if xy_distances is not None and i < len(xy_distances):
            extras.append(f"XY={xy_distances[i]:.2f}m")
        extra_str = f"  ({', '.join(extras)})" if extras else ""
        file_content.append(f"  [{i}] {path}{extra_str}")
    file_content.append("")
    if use_labels and positives_paths is not None:
        file_content.append(f"Positives paths ({len(positives_paths)} total):")
        for path in positives_paths:
            file_content.append(f"  {path}")
        file_content.append("")
    with open(output_path, "w") as file:
        _ = file.write("\n".join(file_content))


def save_preds(predictions, eval_ds, log_dir, save_only_wrong_preds=None,
               use_labels=True, distances=None):
    """For each query, save an image containing the query and its predictions,
    and a file with the paths of the query, its predictions and its positives.

    Parameters
    ----------
    predictions : np.array of shape [num_queries x num_preds_to_viz]
    eval_ds : TestDataset or CrossLaneTestDataset
    log_dir : Path
    save_only_wrong_preds : bool
    use_labels : bool
    distances : np.array of shape [num_queries x num_preds_to_viz] or None
    """
    if use_labels:
        positives_per_query = eval_ds.get_positives()

    has_positions = (hasattr(eval_ds, 'queries_positions')
                     and hasattr(eval_ds, 'database_positions'))

    viz_dir = log_dir / "preds"
    viz_dir.mkdir(parents=True, exist_ok=True)
    for query_index, preds in enumerate(tqdm(predictions, desc=f"Saving preds in {viz_dir}")):
        query_path = eval_ds.queries_paths[query_index]
        list_of_images_paths = [query_path]
        preds_correct = [None]
        for pred_index, pred in enumerate(preds):
            pred_path = eval_ds.database_paths[pred]
            list_of_images_paths.append(pred_path)
            if use_labels:
                is_correct = pred in positives_per_query[query_index]
            else:
                is_correct = None
            preds_correct.append(is_correct)

        if save_only_wrong_preds and preds_correct[1]:
            continue

        query_distances = distances[query_index] if distances is not None else None

        xy_dists = None
        if has_positions:
            q_pos = eval_ds.queries_positions[query_index]
            xy_dists = []
            for pred in preds:
                db_pos = eval_ds.database_positions[pred]
                dx = q_pos['x'] - db_pos['x']
                dy = q_pos['y'] - db_pos['y']
                xy_dists.append(math.sqrt(dx * dx + dy * dy))

        prediction_image = build_prediction_image(
            list_of_images_paths, preds_correct,
            distances=query_distances, xy_distances=xy_dists,
        )
        pred_image_path = viz_dir / f"{query_index:03d}.jpg"
        prediction_image.save(pred_image_path)

        if use_labels:
            positives_paths = [eval_ds.database_paths[idx] for idx in positives_per_query[query_index]]
        else:
            positives_paths = None
        save_file_with_paths(
            query_path=list_of_images_paths[0],
            preds_paths=list_of_images_paths[1:],
            positives_paths=positives_paths,
            output_path=viz_dir / f"{query_index:03d}.txt",
            use_labels=use_labels,
            distances=query_distances,
            xy_distances=xy_dists,
        )
