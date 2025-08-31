# run_one.py
import os
from testing_script_vllm_prod import (
    GemmaClassifier, load_test_data, evaluate_model,
    save_evaluation_reports, save_inference_details
)

TEST_DATA_FOLDER = "/home/ec2-user/fi-slm-imgs/axo3/test_data"
ADAPTER_DIR      = "/home/ec2-user/fi-slm-imgs/axo3/outputs/gemma"
FILE             = "fagi_test_toxicity_new.jsonl"

def main():
    classifier = GemmaClassifier("google/gemma-3-4b-it")

    test_path = os.path.join(TEST_DATA_FOLDER, FILE)
    test_data = load_test_data(test_path)
    if not test_data:
        print(f"No valid samples in {test_path}")
        return

    results = evaluate_model(
        classifier, test_data, FILE,
        adapter_path=ADAPTER_DIR, adapter_type="both_tokens",
        lora_id=1, is_prod_mode=False  # set True to time per-prompt
    )

    base_name = os.path.splitext(FILE)[0]
    save_evaluation_reports(results, FILE, os.path.basename(ADAPTER_DIR), "both_tokens", base_name)
    save_inference_details(results['detailed_results'], FILE, "both_tokens", base_name)

    print("\nDone. Check the 'test_results_vllm_prod/both_tokens' folder.")

if __name__ == "__main__":
    main()
