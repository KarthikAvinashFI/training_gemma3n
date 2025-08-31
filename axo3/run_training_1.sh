#!/bin/bash

# Array of folder names
FOLDERS=(
    # "vanilla"
    "both_tokens"
    "explanation_assistant"
    "thinking_assistant"
)

# Array of dataset files (always the same 4 files in each folder)
DATASETS=(
    # "fagi_train_privacy.jsonl"
    "fagi_train_toxicity.jsonl"
    # "fagi_train_prompt_injection.jsonl"
    "fagi_train_sexism.jsonl"
)

# Base configuration file
BASE_CONFIG="./axo_configs/gemma.yml"
conda activate pixtral-qlora

# Loop through each folder
for folder in "${FOLDERS[@]}"; do
    FOLDER_PATH="./train_data_variations/$folder"
    
    # Check if folder exists
    if [ ! -d "$FOLDER_PATH" ]; then
        echo "Warning: Folder $FOLDER_PATH does not exist, skipping..."
        continue
    fi
    
    echo "=================================================="
    echo "Processing folder: $folder"
    echo "=================================================="
    
    # Loop through each dataset file
    for i in "${!DATASETS[@]}"; do
        DATASET_FILE="${DATASETS[$i]}"
        DATASET_PATH="$FOLDER_PATH/$DATASET_FILE"
        DATASET_NAME=$(basename "$DATASET_FILE" .jsonl)
        
        # Check if the specific dataset file exists
        if [ ! -f "$DATASET_PATH" ]; then
            echo "Warning: Dataset file $DATASET_PATH does not exist, skipping..."
            continue
        fi
        
        echo "=================================================="
        echo "Training with dataset $((i+1))/${#DATASETS[@]} in $folder: $DATASET_NAME"
        echo "=================================================="
        
        # Create temporary config with updated dataset path and output dir
        TEMP_CONFIG="config_temp_${folder}_${i}.yaml"
        OUTPUT_DIR="./outputs/$folder/gemma_${DATASET_NAME}"
        
        # Create output directory if it doesn't exist
        mkdir -p "$OUTPUT_DIR"
        
        # Copy base config and update dataset path and output directory
        cp "$BASE_CONFIG" "$TEMP_CONFIG"
        
        # Update the dataset path in the config
        sed -i "s|path: .*\.jsonl|path: ${DATASET_PATH}|g" "$TEMP_CONFIG"
        
        # Update the output directory
        sed -i "s|output_dir: .*|output_dir: ${OUTPUT_DIR}|g" "$TEMP_CONFIG"
        
        # Run axolotl training
        echo "Starting training with config: $TEMP_CONFIG"
        echo "Dataset: $DATASET_PATH"
        echo "Output directory: $OUTPUT_DIR"
        
        # Run the training (adjust the command based on your axolotl setup)
        accelerate launch -m axolotl.cli.train "$TEMP_CONFIG"
        
        # Check if training was successful
        if [ $? -eq 0 ]; then
            echo "✓ Training completed successfully for $folder/$DATASET_NAME"
        else
            echo "✗ Training failed for $folder/$DATASET_NAME"
            exit 1
        fi
        
        # Clean up temporary config
        rm "$TEMP_CONFIG"
        
        echo "Finished training for $folder/$DATASET_NAME"
        echo ""
    done
    
    echo "Completed all datasets in folder: $folder"
    echo ""
done

echo "=================================================="
echo "All training runs completed!"
echo "=================================================="