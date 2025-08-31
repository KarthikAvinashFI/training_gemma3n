import os
import shutil
import subprocess
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# --- CONFIGURATION (Match your test script) ---
BASE_MODEL = "google/gemma-3-4b-it"
ADAPTER_BASE_PATH = "/home/ec2-user/fi-slm/axo3/outputs/"
TEMP_MERGED_MODEL_PATH = "/tmp/merged_model" # Temporary location to save merged models
TENSORRT_ENGINE_BASE_PATH = "trt_engines" # Final output for TRT engines

ADAPTER_VARIANTS_TO_BUILD = [
    "vanilla",
    "explanation_assistant",
    "thinking_assistant",
    "both_tokens"
]

# --- Find test files to determine which models to build ---
TEST_DATA_FOLDER = "/home/ec2-user/fi-slm/axo3/test_data"
test_files = [f for f in os.listdir(TEST_DATA_FOLDER) if f.endswith('.jsonl')]
model_names_to_build = {os.path.splitext(f)[0].replace("test", "train") for f in test_files}

print(f"Found model names to build from test files: {model_names_to_build}")

def build_engine(model_path: str, engine_dir: str):
    """Builds a TensorRT-LLM engine from a Hugging Face model."""
    print(f"Building TensorRT engine for model at: {model_path}")
    print(f"Output engine directory: {engine_dir}")

    build_command = [
        'trtllm-build',
        '--checkpoint_dir', model_path,
        '--output_dir', engine_dir,
        '--gemm_plugin', 'bfloat16', # Use bfloat16 to match your original script
        '--gpt_attention_plugin', 'bfloat16'
    ]

    # For Gemma, you may need to specify the architecture
    # build_command.extend(['--model_config', 'path/to/gemma_config.json']) # If needed

    try:
        subprocess.run(build_command, check=True, capture_output=True, text=True)
        print(f"✅ Successfully built engine at {engine_dir}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Error building engine for {model_path}.")
        print(f"Stderr: {e.stderr}")
        print(f"Stdout: {e.stdout}")
        raise

def main():
    """Main function to build engines for all variants."""
    os.makedirs(TENSORRT_ENGINE_BASE_PATH, exist_ok=True)

    # 1. Build engine for the base model
    print("\n--- Building Base Model Engine ---")
    base_engine_dir = os.path.join(TENSORRT_ENGINE_BASE_PATH, "base_model")
    if not os.path.exists(base_engine_dir):
        build_engine(BASE_MODEL, base_engine_dir)
    else:
        print(f"Engine for base_model already exists at {base_engine_dir}. Skipping.")

    # 2. Build engines for each adapter variant
    print("\n--- Building Fine-Tuned Adapter Engines ---")
    for variant in ADAPTER_VARIANTS_TO_BUILD:
        for model_name in model_names_to_build:
            adapter_name = f"gemma_{model_name}"
            adapter_path = os.path.join(ADAPTER_BASE_PATH, variant, adapter_name)
            engine_dir = os.path.join(TENSORRT_ENGINE_BASE_PATH, variant, adapter_name)

            if not os.path.exists(adapter_path):
                print(f"⚠️ Adapter not found, skipping: {adapter_path}")
                continue

            if os.path.exists(engine_dir):
                print(f"Engine for {variant}/{adapter_name} already exists. Skipping.")
                continue

            print(f"\nProcessing adapter: {adapter_path}")

            # Clean up previous temporary model if it exists
            if os.path.exists(TEMP_MERGED_MODEL_PATH):
                shutil.rmtree(TEMP_MERGED_MODEL_PATH)

            # Load base model
            model = AutoModelForCausalLM.from_pretrained(
                BASE_MODEL,
                torch_dtype=torch.bfloat16,
                device_map="auto"
            )
            # Load and merge adapter
            model = PeftModel.from_pretrained(model, adapter_path)
            model = model.merge_and_unload()
            print("✓ LoRA adapter merged.")

            # Save the merged model to a temporary directory
            model.save_pretrained(TEMP_MERGED_MODEL_PATH)
            # Also save the tokenizer
            tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
            tokenizer.save_pretrained(TEMP_MERGED_MODEL_PATH)
            print(f"✓ Merged model saved to {TEMP_MERGED_MODEL_PATH}")

            # Build the engine from the saved merged model
            build_engine(TEMP_MERGED_MODEL_PATH, engine_dir)

            # Clean up the temporary merged model
            shutil.rmtree(TEMP_MERGED_MODEL_PATH)
            print(f"✓ Cleaned up temporary directory.")
            # Unload model from memory
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()