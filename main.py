import parser
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import faiss
from loguru import logger
from torch.utils.data import DataLoader
from torch.utils.data.dataset import Subset
from tqdm import tqdm

import visualizations
import vpr_models
from test_dataset import TestDataset


def evaluate_dataset(test_ds, model, args, log_dir, predictions_top_k):
    """Run descriptor extraction, FAISS retrieval, and metric computation on one dataset.

    Returns (predictions, recalls_str, cross_lane_str) where the latter two may be None.
    """
    logger.info(f"Evaluating {test_ds}")
    log_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        logger.debug("Extracting database descriptors for evaluation/testing")
        database_subset_ds = Subset(test_ds, list(range(test_ds.num_database)))
        database_dataloader = DataLoader(
            dataset=database_subset_ds, num_workers=args.num_workers, batch_size=args.batch_size
        )
        all_descriptors = np.empty((len(test_ds), args.descriptors_dimension), dtype="float32")
        for images, indices in tqdm(database_dataloader):
            descriptors = model(images.to(args.device))
            descriptors = descriptors.cpu().numpy()
            all_descriptors[indices.numpy(), :] = descriptors

        logger.debug("Extracting queries descriptors for evaluation/testing")
        queries_subset_ds = Subset(
            test_ds, list(range(test_ds.num_database, test_ds.num_database + test_ds.num_queries))
        )
        queries_dataloader = DataLoader(dataset=queries_subset_ds, num_workers=args.num_workers, batch_size=1)
        for images, indices in tqdm(queries_dataloader):
            descriptors = model(images.to(args.device))
            descriptors = descriptors.cpu().numpy()
            all_descriptors[indices.numpy(), :] = descriptors

    queries_descriptors = all_descriptors[test_ds.num_database:]
    database_descriptors = all_descriptors[:test_ds.num_database]

    if args.save_descriptors:
        logger.info(f"Saving the descriptors in {log_dir}")
        np.save(log_dir / "queries_descriptors.npy", queries_descriptors)
        np.save(log_dir / "database_descriptors.npy", database_descriptors)

    faiss_index = faiss.IndexFlatL2(args.descriptors_dimension)
    faiss_index.add(database_descriptors)
    del database_descriptors, all_descriptors

    logger.debug("Calculating metrics")
    distances, predictions = faiss_index.search(queries_descriptors, predictions_top_k)

    recalls_str = None
    cross_lane_str = None

    if args.use_labels:
        positives_per_query = test_ds.get_positives()

        # Standard R@K
        recalls = np.zeros(len(args.recall_values))
        for query_index, preds in enumerate(predictions):
            for i, n in enumerate(args.recall_values):
                if np.any(np.isin(preds[:n], positives_per_query[query_index])):
                    recalls[i:] += 1
                    break
        recalls = recalls / test_ds.num_queries * 100
        recalls_str = ", ".join([f"R@{val}: {rec:.1f}" for val, rec in zip(args.recall_values, recalls)])
        logger.info(f"  {recalls_str}")

        # Cross-lane metrics: Top1 accuracy + Top3 all-correct
        if args.cross_lane_folder:
            top1_correct = 0
            top3_all_correct = 0

            for query_index, preds in enumerate(predictions):
                positives = positives_per_query[query_index]

                if preds[0] in positives:
                    top1_correct += 1

                top3_preds = preds[:3]
                if all(p in positives for p in top3_preds):
                    top3_all_correct += 1

            top1_acc = top1_correct / test_ds.num_queries * 100
            top3_acc = top3_all_correct / test_ds.num_queries * 100
            cross_lane_str = (
                f"Top1: {top1_acc:.1f}% ({top1_correct}/{test_ds.num_queries}), "
                f"Top3_AllCorrect: {top3_acc:.1f}% ({top3_all_correct}/{test_ds.num_queries})"
            )
            logger.info(f"  {cross_lane_str}")

    if args.num_preds_to_save != 0:
        logger.info("Saving predictions")
        visualizations.save_preds(
            predictions[:, :args.num_preds_to_save], test_ds, log_dir, args.save_only_wrong_preds, args.use_labels,
            distances=distances[:, :args.num_preds_to_save],
        )

    return predictions, recalls_str, cross_lane_str


def main(args):
    start_time = datetime.now()

    logger.remove()
    log_dir = Path("logs") / args.log_dir / start_time.strftime("%Y-%m-%d_%H-%M-%S")
    logger.add(sys.stdout, colorize=True, format="<green>{time:%Y-%m-%d %H:%M:%S}</green> {message}", level="INFO")
    logger.add(log_dir / "info.log", format="<green>{time:%Y-%m-%d %H:%M:%S}</green> {message}", level="INFO")
    logger.add(log_dir / "debug.log", level="DEBUG")
    logger.info(" ".join(sys.argv))
    logger.info(f"Arguments: {args}")
    logger.info(
        f"Testing with {args.method} with a {args.backbone} backbone "
        f"and descriptors dimension {args.descriptors_dimension}"
    )
    logger.info(f"The outputs are being saved in {log_dir}")

    model = vpr_models.get_model(args.method, args.backbone, args.descriptors_dimension,
                                    checkpoint=getattr(args, 'checkpoint', None))
    model = model.eval().to(args.device)

    predictions_top_k = max(args.recall_values)
    if args.cross_lane_folder:
        predictions_top_k = max(predictions_top_k, 3)

    if args.cross_lane_folder:
        from cross_lane_dataset import create_cross_lane_datasets, ParkingEvalTransform

        transform = None
        if args.use_custom_transform:
            transform = ParkingEvalTransform(
                target_size=(1920, 1080),
                crop_top=args.crop_top,
                crop_height=args.crop_height,
                crop_width=args.crop_width,
                final_scale=args.final_scale,
            )

        datasets = create_cross_lane_datasets(
            dataset_folder=args.cross_lane_folder,
            camera=args.camera,
            horizontal_threshold=args.horizontal_threshold,
            height_threshold=args.height_threshold,
            transform=transform,
            image_size=args.image_size,
        )

        summary = {}
        for test_ds in datasets:
            ds_log_dir = log_dir / test_ds.dataset_name
            _, recalls_str, cross_lane_str = evaluate_dataset(
                test_ds, model, args, ds_log_dir, predictions_top_k
            )
            summary[test_ds.dataset_name] = {
                "recalls": recalls_str,
                "cross_lane": cross_lane_str,
            }

        logger.info("=" * 70)
        logger.info("Cross-Lane Evaluation Summary")
        logger.info("=" * 70)
        for name, results in summary.items():
            logger.info(f"  {name}: {results['cross_lane']}")
        logger.info("=" * 70)

    else:
        test_ds = TestDataset(
            args.database_folder,
            args.queries_folder,
            positive_dist_threshold=args.positive_dist_threshold,
            image_size=args.image_size,
            use_labels=args.use_labels,
        )
        evaluate_dataset(test_ds, model, args, log_dir, predictions_top_k)

    logger.info(f"Total time: {datetime.now() - start_time}")


if __name__ == "__main__":
    args = parser.parse_arguments()
    main(args)
