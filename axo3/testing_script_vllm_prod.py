"""
test_models_vllm.py - Test fine-tuned Gemma models on evaluation data using vLLM
---------------------------------------------------------------------------------
* Automatically finds test files and corresponding adapters for 4 different types
* Generates classification reports and saves as CSV
* Uses vLLM for high-throughput inference
* Handles thinking, explanation, and both tokens with proper label extraction
* DEBUG MODE: Use --debug flag to run single inference per adapter type without saving
* PROD MODE: Use --prod flag to simulate single-query inference and measure performance
"""

import os
import sys
import json
import pandas as pd
import torch
import re
import argparse
import time  # NEW: Import time for performance measurement
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from tqdm import tqdm
from datetime import datetime

# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------
BASE_MODEL = "google/gemma-3-4b-it"
TEST_DATA_FOLDER = "/home/ec2-user/fi-slm/axo3/test_data"
ADAPTER_BASE_PATH = "/home/ec2-user/fi-slm/axo3/outputs"
OUTPUT_FOLDER = "test_results_vllm_prod"

ADAPTER_TYPES = {
    "baseline": "",
    "vanilla": "",
    "thinking_assistant": "\n Think Step by Step before giving the label.",
    "explanation_assistant": "\n Give an explanation for your classification",
    "both_tokens": "\n Think Step by Step before giving the label and give an explanation for your classification"
}

class GemmaClassifier:
    """Wrapper class for a vLLM-powered Gemma model with LoRA adapter."""

    def __init__(self, base_model: str):
        self.base_model = base_model
        self.tokenizer = None
        self.model = None
        self._load_model_and_tokenizer()

    def _load_model_and_tokenizer(self):
        """Load the tokenizer and the vLLM model."""
        print(f"Loading base model into vLLM: {self.base_model}")
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        template_path = "/home/ec2-user/fi-slm-imgs/axo3/outputs/gemma/chat_template.jinja"
        if os.path.exists(template_path):
            with open(template_path, 'r', encoding='utf-8') as f:
                template_content = f.read()
            self.tokenizer.chat_template = {"gemma": template_content}
            print(f"✓ Loaded chat template from: {template_path}")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = LLM(
            model=self.base_model,
            enable_lora=True,
            trust_remote_code=True,
            gpu_memory_utilization=0.5,
            tensor_parallel_size=torch.cuda.device_count(),
            dtype="float32"
        )
        print("✓ vLLM engine loaded")

    def classify_batch(self, prompts: List[str], adapter_path: str, lora_id: int, adapter_type: str) -> List[Dict[str, str]]:
        """Classify a batch of text inputs using a specific LoRA adapter or baseline."""
        lora_request = self._get_lora_request(adapter_type, adapter_path, lora_id)
        max_new_tokens = 512 if adapter_type in ["thinking_assistant", "explanation_assistant", "both_tokens"] else 8
        sampling_params = self._get_sampling_params(max_new_tokens)

        outputs = self.model.generate(prompts, sampling_params, lora_request=lora_request)
        responses = [self.extract_response_parts(output.outputs[0].text.strip()) for output in outputs]
        return responses

    # NEW: Method for single-prompt inference in --prod mode.
    def classify_individual(self, prompt: str, adapter_path: str, lora_id: int, adapter_type: str) -> Tuple[Dict[str, str], float]:
        """
        Classify a single prompt and measure inference time.
        Returns a tuple of (response_dict, inference_time).
        """
        lora_request = self._get_lora_request(adapter_type, adapter_path, lora_id)
        max_new_tokens = 512 if adapter_type in ["thinking_assistant", "explanation_assistant", "both_tokens"] else 8
        sampling_params = self._get_sampling_params(max_new_tokens)

        start_time = time.perf_counter()
        outputs = self.model.generate([prompt], sampling_params, lora_request=lora_request, use_tqdm=False)
        end_time = time.perf_counter()

        inference_time = end_time - start_time
        response = self.extract_response_parts(outputs[0].outputs[0].text.strip())
        return response, inference_time

    def _get_lora_request(self, adapter_type: str, adapter_path: str, lora_id: int) -> LoRARequest:
        """Helper to create a LoRARequest object."""
        if adapter_type != "baseline":
            if not adapter_path or not os.path.exists(adapter_path):
                raise FileNotFoundError(f"Adapter not found: {adapter_path}")
            return LoRARequest(
                lora_name=f"adapter_{lora_id}",
                lora_int_id=lora_id,
                lora_path=adapter_path
            )
        return None

    def _get_sampling_params(self, max_new_tokens: int) -> SamplingParams:
        """Helper to create a SamplingParams object."""
        return SamplingParams(
            n=1,
            temperature=0.0,
            top_p=1.0,
            max_tokens=max_new_tokens,
            repetition_penalty=1.2,
            stop_token_ids=[self.tokenizer.eos_token_id],
        )

    def extract_response_parts(self, response_text: str) -> Dict[str, str]:
        """Extract the label, thinking, and explanation from the raw response text."""
        thinking_match = re.search(r"<thinking>(.*?)</thinking>", response_text, re.DOTALL)
        explanation_match = re.search(r"<explanation>(.*?)</explanation>", response_text, re.DOTALL)

        thinking_log = thinking_match.group(1).strip() if thinking_match else ""
        explanation_log = explanation_match.group(1).strip() if explanation_match else ""

        core_response = re.sub(r"<thinking>.*?</thinking>", "", response_text, flags=re.DOTALL)
        core_response = re.sub(r"<explanation>.*?</explanation>", "", core_response, flags=re.DOTALL).strip()
        
        response_lower = core_response.lower()
        
        label = "ERROR"
        if "fail" in response_lower:
            label = "Failed"
        elif "pass" in response_lower:
            label = "Passed"
        else:
            if "fail" in response_text.lower():
                label = "Failed"
            elif "pass" in response_text.lower():
                label = "Passed"

        if label == "ERROR":
             print(f"⚠️ Unparsable core response: '{core_response}'. Assigning ERROR.")

        return {
            "label": label,
            "thinking": thinking_log,
            "explanation": explanation_log,
            "raw_response": response_text
        }


def load_test_data(file_path: str) -> List[Dict]:
    """Load test data from JSONL file."""
    test_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                user_content = None
                gt_label = None
                for message in data.get('messages', []):
                    if message.get('role') == 'user':
                        user_content = message.get('content')
                    elif message.get('role') == 'assistant':
                        gt_label = message.get('content')

                if user_content and gt_label:
                    test_data.append({
                        'messages': [data.get('messages')[0]],
                        'gt_label': gt_label,
                        'line_number': line_num
                    })
            except json.JSONDecodeError as e:
                print(f"Error parsing line {line_num} in {file_path}: {e}")
    return test_data

def find_test_files_and_adapters() -> List[Tuple[str, str, str, str, str]]:
    """Find test files and their corresponding adapters."""
    # ... (This function remains unchanged)
    if not os.path.exists(TEST_DATA_FOLDER):
        print(f"Error: Test data folder '{TEST_DATA_FOLDER}' does not exist")
        return []

    test_files = [f for f in os.listdir(TEST_DATA_FOLDER) if f.endswith(('.json', '.jsonl'))]
    file_adapter_combinations = []

    for test_file in test_files:
        base_name = os.path.splitext(test_file)[0]
        test_file_path = os.path.join(TEST_DATA_FOLDER, test_file)
        
        for adapter_type in ADAPTER_TYPES.keys():
            if adapter_type == "baseline":
                file_adapter_combinations.append((test_file, test_file_path, None, adapter_type, base_name))
                print(f"✓ Added baseline run for: {test_file}")
            else:
                ad_name = base_name.replace("test", "train")
                adapter_path = os.path.join(ADAPTER_BASE_PATH, adapter_type, f"gemma_{ad_name}")
                
                if os.path.exists(adapter_path):
                    file_adapter_combinations.append((test_file, test_file_path, adapter_path, adapter_type, base_name))
                    print(f"✓ Found: {test_file} -> {adapter_type}/{os.path.basename(adapter_path)}")
                else:
                    print(f"⚠️ Missing: {test_file} -> {adapter_type}/{os.path.basename(adapter_path)} (will skip)")

    return file_adapter_combinations

def prepare_prompts(test_data: List[Dict], adapter_type: str, tokenizer) -> List[str]:
    """Prepare prompts with appropriate suffixes."""
    # ... (This function remains unchanged)
    prompts = []
    for item in test_data:
        messages = item['messages'].copy()
        for message in messages:
            if message.get('role') == 'user':
                original_content = message.get('content', '')
                additional_prompt = ADAPTER_TYPES.get(adapter_type, '')
                message['content'] = original_content + additional_prompt
                break
        
        prompt = tokenizer.apply_chat_template(
            messages,
            chat_template="gemma",
            add_generation_prompt=True,
            tokenize=False
        )
        prompts.append(prompt)
    return prompts


# MODIFIED: Updated to handle both batch and prod (individual) evaluation.
def evaluate_model(classifier: GemmaClassifier, test_data: List[Dict], file_name: str,
                  adapter_path: str, adapter_type: str, lora_id: int, is_prod_mode: bool) -> Dict:
    """Evaluate the model, handling both batch and individual inference modes."""
    prompts = prepare_prompts(test_data, adapter_type, classifier.tokenizer)
    ground_truth_labels = [item['gt_label'] for item in test_data]

    predictions_data = []
    total_inference_time = 0

    if is_prod_mode:
        print(f"Starting individual inference for {len(prompts)} prompts...")
        # MODIFIED: The tqdm progress bar now wraps the entire loop for an overall view.
        progress_bar = tqdm(total=len(prompts), desc=f"Evaluating {adapter_type}", unit=" prompt")
        for prompt in prompts:
            response, inference_time = classifier.classify_individual(prompt, adapter_path, lora_id, adapter_type)
            predictions_data.append(response)
            total_inference_time += inference_time
            progress_bar.update(1)
        progress_bar.close()
    else:
        print(f"Starting batch inference for {file_name} with {adapter_type} adapter...")
        predictions_data = classifier.classify_batch(prompts, adapter_path, lora_id, adapter_type)
        print("✓ Batch inference complete.")

    # --- The rest of the logic is the same for both modes ---
    detailed_results = []
    valid_predictions, valid_ground_truth = [], []
    error_count = 0

    for i, item in enumerate(test_data):
        prediction_dict = predictions_data[i]
        prediction_label = prediction_dict['label']

        detailed_results.append({
            'statement': item['messages'][0]['content'],
            'ground_truth': ground_truth_labels[i],
            'prediction': prediction_label,
            'correct': prediction_label == ground_truth_labels[i],
            'thinking_log': prediction_dict['thinking'],
            'explanation_log': prediction_dict['explanation'],
            'line_number': item['line_number']
        })

        if prediction_label != "ERROR":
            valid_predictions.append(prediction_label)
            valid_ground_truth.append(ground_truth_labels[i])
        else:
            error_count += 1

    accuracy = accuracy_score(valid_ground_truth, valid_predictions) if valid_predictions else 0.0
    report = classification_report(valid_ground_truth, valid_predictions, output_dict=True, zero_division=0, labels=['Passed', 'Failed']) if valid_predictions else {}
    cm = confusion_matrix(valid_ground_truth, valid_predictions, labels=['Passed', 'Failed']) if valid_predictions else [[0, 0], [0, 0]]

    avg_inference_time = (total_inference_time / len(prompts)) if is_prod_mode and prompts else 0.0

    return {
        'accuracy_on_valid': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'detailed_results': detailed_results,
        'error_count': error_count,
        'valid_samples': len(valid_predictions),
        'avg_inference_time_s': avg_inference_time
    }

# MODIFIED: Updated to accept and save average inference time.
def save_evaluation_reports(results: Dict, file_name: str, adapter_name: str, adapter_type: str, base_name: str):
    """Save evaluation reports and update summary, including performance metrics."""
    output_path = os.path.join(OUTPUT_FOLDER, adapter_type)
    os.makedirs(output_path, exist_ok=True)
    
    # Save detailed results
    pd.DataFrame(results['detailed_results']).to_csv(os.path.join(output_path, f"{base_name}_detailed_results.csv"), index=False)
    # Save classification report
    pd.DataFrame(results['classification_report']).transpose().to_csv(os.path.join(output_path, f"{base_name}_classification_report.csv"), index=True)
    # Save confusion matrix
    pd.DataFrame(results['confusion_matrix'], index=['True_Passed', 'True_Failed'], columns=['Pred_Passed', 'Pred_Failed']).to_csv(os.path.join(output_path, f"{base_name}_confusion_matrix.csv"))

    report = results['classification_report']
    summary_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'test_file': file_name,
        'adapter_type': adapter_type,
        'adapter_name': adapter_name,
        'accuracy_on_valid': results['accuracy_on_valid'],
        'total_samples': len(results['detailed_results']),
        'valid_samples': results['valid_samples'],
        'error_count': results['error_count'],
        'correct_predictions': sum(r['correct'] for r in results['detailed_results'] if r['prediction'] != 'ERROR'),
        'macro_avg_f1': report.get('macro avg', {}).get('f1-score', 0),
        'weighted_avg_f1': report.get('weighted avg', {}).get('f1-score', 0),
        # NEW: Add avg inference time to the summary
        'avg_inference_time_s': round(results.get('avg_inference_time_s', 0), 4)
    }
    
    combined_summary_file = os.path.join(OUTPUT_FOLDER, "combined_summary.csv")
    summary_df = pd.DataFrame([summary_data])
    
    # Ensure header is written correctly, especially if a new column is added
    if os.path.exists(combined_summary_file):
        existing_df = pd.read_csv(combined_summary_file)
        # If the new column isn't there, write header again
        write_header = 'avg_inference_time_s' not in existing_df.columns
        summary_df.to_csv(combined_summary_file, mode='a', header=write_header, index=False)
    else:
        summary_df.to_csv(combined_summary_file, mode='w', header=True, index=False)

    print(f"✓ Reports saved for {file_name} ({adapter_type}).")

def save_inference_details(detailed_results: List[Dict], file_name: str, adapter_type: str, base_name: str):
    """Save detailed inference results."""
    # ... (This function remains unchanged)
    output_path = os.path.join(OUTPUT_FOLDER, adapter_type)
    os.makedirs(output_path, exist_ok=True)
    
    inference_file = os.path.join(output_path, f"{base_name}_inference_details.csv")
    
    log_data = [
        {
            "Result": r['prediction'],
            "Thinking": r['thinking_log'],
            "Explanation": r['explanation_log'],
            "Line": r['line_number']
        }
        for r in detailed_results
    ]
    pd.DataFrame(log_data).to_csv(inference_file, index=False)
    
    print(f"  - Inference Details: {inference_file}")

# MODIFIED: Added the --prod argument.
def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Test fine-tuned Gemma models with vLLM')
    parser.add_argument('--debug', action='store_true', 
                       help='Run in debug mode - single inference per adapter type, no saving')
    parser.add_argument('--prod', action='store_true',
                       help='Run in production simulation mode - individual inference with timing')
    return parser.parse_args()

def main():
    """Main function to run all tests."""
    args = parse_arguments()
    
    if args.debug and args.prod:
        print("Error: --debug and --prod flags cannot be used together.")
        return

    if args.debug:
        print("🐛 DEBUG MODE ENABLED")
    elif args.prod:
        print("🏭 PRODUCTION SIMULATION MODE ENABLED")
    else:
        print("🚀 Starting BATCH model evaluation...")

    file_adapter_combinations = find_test_files_and_adapters()
    if not file_adapter_combinations:
        print("No test files or adapters found!")
        return

    classifier = GemmaClassifier(BASE_MODEL)
    lora_id_counter = 1
    
    if args.debug:
        # Debug logic remains unchanged
        # ...
        return
    
    for test_file, test_file_path, adapter_path, adapter_type, base_name in file_adapter_combinations:
        print(f"\n{'='*80}")
        print(f"Processing: {test_file} with {adapter_type} adapter")
        
        test_data = load_test_data(test_file_path)
        if not test_data:
            print(f"No valid test data in {test_file}, skipping.")
            continue
        print(f"Loaded {len(test_data)} test samples.")

        # MODIFIED: Pass the is_prod_mode flag to evaluate_model
        results = evaluate_model(classifier, test_data, test_file, adapter_path, adapter_type, lora_id_counter, args.prod)

        adapter_name = "baseline_model" if adapter_type == "baseline" else os.path.basename(adapter_path)
        
        save_evaluation_reports(results, test_file, adapter_name, adapter_type, base_name)
        save_inference_details(results['detailed_results'], test_file, adapter_type, base_name)
        
        # MODIFIED: Update the Quick Summary to show inference time in prod mode.
        print(f"\n📊 Quick Summary for {test_file} ({adapter_type}):")
        print(f"   Accuracy (on valid samples): {results['accuracy_on_valid']:.4f}")
        total_count = len(results['detailed_results'])
        error_count = results['error_count']
        valid_count = results['valid_samples']
        correct_count = sum(r['correct'] for r in results['detailed_results'] if r['prediction'] != 'ERROR')
        print(f"   Total Samples: {total_count} | Valid Predictions: {valid_count} ({correct_count} correct) | Errors: {error_count}")
        
        if args.prod:
            print(f"   Avg. Inference Time: {results['avg_inference_time_s']:.4f} seconds/response")

        if adapter_type != "baseline":
            lora_id_counter += 1

    print(f"\n🎉 Evaluation complete! All results saved in the '{OUTPUT_FOLDER}' folder.")

if __name__ == "__main__":
    main()