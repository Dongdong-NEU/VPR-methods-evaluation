#!/bin/bash

# Cross-lane evaluation using VPR-methods-evaluation framework
#
# Evaluates place recognition across left/right lanes for specified cameras.
# Replaces the old scripts/run_test_cross_lane.sh with support for 20+ VPR methods.
#
# Usage:
#   bash run_cross_lane.sh

CROSS_LANE_FOLDER="/mnt/public-data/user/leizhang/EigenPlaces_data/dr_data_v1/不同车道数据/1070648457"

python3 main.py \
    --method=eigenplaces \
    --backbone=ResNet50 \
    --descriptors_dimension=2048 \
    --cross_lane_folder="${CROSS_LANE_FOLDER}" \
    --camera=all \
    --horizontal_threshold=6.0 \
    --height_threshold=1.0 \
    --use_custom_transform \
    --crop_width=1440 \
    --crop_height=800 \
    --crop_top=0 \
    --final_scale=0.5 \
    --batch_size=64 \
    --num_workers=4 \
    --log_dir=cross_lane_eigenplaces

# Other methods can be evaluated by changing --method, e.g.:
#
# python3 main.py \
#     --method=cosplace \
#     --backbone=ResNet50 \
#     --descriptors_dimension=512 \
#     --cross_lane_folder="${CROSS_LANE_FOLDER}" \
#     --camera=camera_1 \
#     --horizontal_threshold=6.0 \
#     --height_threshold=1.0 \
#     --batch_size=64 \
#     --log_dir=cross_lane_cosplace


# python3 main.py \
#     --method=eigenplaces \
#     --backbone=ResNet50 \
#     --descriptors_dimension=2048 \
#     --cross_lane_folder="/mnt/public-data/user/leizhang/EigenPlaces_data/dr_data_v1/不同车道数据/1070648457" \
#     --camera=camera_1 \
#     --use_custom_transform \
#     --crop_width=1440 --crop_height=800 --final_scale=0.5 \
#     --num_preds_to_save=3 \
#     --log_dir=cross_lane_viz_all