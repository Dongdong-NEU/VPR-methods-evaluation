python3 main.py --method=eigenplaces \
    --backbone=ResNet50 --descriptors_dimension=2048 \
    --database_folder=toy_dataset/database --queries_folder=toy_dataset/queries \
    --no_labels --image_size 200 200 --num_preds_to_save 3 \
    --log_dir toy_experiment