"""
test_models.py - Test fine-tuned Gemma models on evaluation data
----------------------------------------------------------------
* Simulates a production environment with single-sentence inference.
* Uses torch.compile for low-latency inference AFTER a one-time warmup.
* Automatically finds test files and corresponding adapters.
* Injects specific instructions into prompts based on the adapter variant.
* Evaluates a base model and several fine-tuned adapter variants.
"""

import os
import sys
import json
import pandas as pd
import torch
import re
import copy
from pathlib import Path
from typing import Dict, List, Tuple
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import (AutoTokenizer, AutoModelForCausalLM)
from peft import PeftModel
from tqdm import tqdm
from datetime import datetime

# --- Enable torch.compile for low-latency production inference ---
os.environ["TORCH_COMPILE_BACKEND"] = "inductor"
torch.backends.cudnn.allow_tf32 = True
torch.backends.cuda.matmul.allow_tf32 = True

# -------------------------------------------------------------------
# CONFIGURATION
# -------------------------------------------------------------------
BASE_MODEL = "google/gemma-3-4b-it"
TEST_DATA_FOLDER = "/home/ec2-user/fi-slm/axo3/test_data"
ADAPTER_BASE_PATH = "/home/ec2-user/fi-slm/axo3/outputs/"
OUTPUT_FOLDER = "test_results_trt"

ADAPTER_VARIANTS = [
    "base_model",
    "vanilla",
    "explanation_assistant",
    "thinking_assistant",
    "both_tokens"
]

VARIANT_INSTRUCTIONS = {
    "thinking_assistant": "\nThink Step by Step before giving the label.",
    "explanation_assistant": "\nGive an explanation for your classification.",
    "both_tokens": "\nThink Step by Step before giving the label and give an explanation for your classification."
}

class GemmaClassifier:
    """Wrapper class for Gemma model, optimized for single-request inference."""

    def __init__(self, base_model: str, adapter_path: str = None):
        self.base_model = base_model
        self.adapter_path = adapter_path
        self.tokenizer = None
        self.model = None
        self._load_and_compile_model()

    def _load_and_compile_model(self):
        """Load the tokenizer and model, then compile for fast inference."""
        print(f"Loading base model: {self.base_model}")

        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model, trust_remote_code=True)
        template_path = "/home/ec2-user/fi-slm/axo3/outputs/vanilla/gemma_fagi_train_privacy/chat_template.jinja"
        if os.path.exists(template_path):
            with open(template_path, 'r', encoding='utf-8') as f:
                template_content = f.read()
            self.tokenizer.chat_template = {"gemma": template_content}
            print(f"✓ Loaded chat template from: {template_path}")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.base_model,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        if self.adapter_path and os.path.exists(self.adapter_path):
            print(f"Loading LoRA adapter: {self.adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, self.adapter_path)
            print("✓ LoRA adapter loaded")
            self.model = self.model.merge_and_unload()
            print("✓ LoRA adapter merged and unloaded")
        elif self.adapter_path:
            print(f"⚠️ Adapter path not found: {self.adapter_path}. Using base model.")
        else:
            print("✓ Using base model without adapter.")
            
        print("\nCompiling model with torch.compile... (This one-time warmup may take several minutes)")
        self.model = torch.compile(self.model, backend="inductor", mode="reduce-overhead")
        print("✓ Model compiled successfully! Ready for fast inference.")


    # --- REVERTED to single-inference method ---
    def classify(self, messages: List[Dict], adapter_variant: str) -> Dict[str, str]:
        """
        Classify a single input, injecting variant-specific instructions and parsing special tags.
        Returns a dictionary with 'label', 'thinking', and 'explanation'.
        """
        max_new_tokens = 256
        if adapter_variant in ["base_model", "vanilla"]:
            max_new_tokens = 10
        elif adapter_variant == "both_tokens":
            max_new_tokens = 512

        modified_messages = copy.deepcopy(messages)
        instruction = VARIANT_INSTRUCTIONS.get(adapter_variant)
        if instruction:
            for msg in reversed(modified_messages):
                if msg.get('role') == 'user':
                    msg['content'] += instruction
                    break
        
        prompt = self.tokenizer.apply_chat_template(
            modified_messages,
            chat_template="gemma",
            add_generation_prompt=True,
            tokenize=False
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        inputs.pop("token_type_ids", None)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        full_response = self.tokenizer.decode(
            outputs[0][inputs['input_ids'].shape[1]:], 
            skip_special_tokens=True
        ).strip()
        
        thinking_match = re.search(r"<thinking>(.*?)</thinking>", full_response, re.DOTALL)
        explanation_match = re.search(r"<explanation>(.*?)</explanation>", full_response, re.DOTALL)

        thinking_log = thinking_match.group(1).strip() if thinking_match else ""
        explanation_log = explanation_match.group(1).strip() if explanation_match else ""

        core_response = re.sub(r"<thinking>.*?</thinking>", "", full_response, flags=re.DOTALL)
        core_response = re.sub(r"<explanation>.*?</explanation>", "", core_response, flags=re.DOTALL).strip()
        
        response_lower = core_response.lower()
        
        label = "ERROR"
        if "fail" in response_lower:
            label = "Failed"
        elif "pass" in response_lower:
            label = "Passed"
        else:
            print(f"⚠️ Unparsable core response: '{core_response}'. Assigning ERROR.")
            
        return {
            "label": label,
            "thinking": thinking_log,
            "explanation": explanation_log
        }


# ... (load_test_data, create_evaluation_plan, save_results, save_inference_details are unchanged) ...
def load_test_data(file_path: str) -> List[Dict]:
    """Load test data from JSONL file."""
    test_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            try:
                data = json.loads(line.strip())
                messages = data.get('messages')
                if messages and len(messages) >= 2:
                    test_data.append({
                        'messages': [messages[0]], # The user prompt
                        'gt_label': messages[-1].get('content'), # The assistant's label
                        'line_number': line_num
                    })
            except (json.JSONDecodeError, IndexError, TypeError) as e:
                print(f"Error parsing or processing JSON on line {line_num} in {file_path}: {e}")
    return test_data


def create_evaluation_plan() -> List[Tuple[str, str, str, str]]:
    """Create a plan of all (file, variant, adapter_path) combinations."""
    if not os.path.exists(TEST_DATA_FOLDER):
        print(f"Error: Test data folder '{TEST_DATA_FOLDER}' does not exist")
        return []
    test_files = [f for f in os.listdir(TEST_DATA_FOLDER) if f.endswith('.jsonl')]
    evaluation_plan = []
    print("🔎 Creating evaluation plan...")
    for test_file in test_files:
        test_file_path = os.path.join(TEST_DATA_FOLDER, test_file)
        base_name = os.path.splitext(test_file)[0]
        ad_name = base_name.replace("test", "train")
        for variant in ADAPTER_VARIANTS:
            if variant == "base_model":
                adapter_path = None
                print(f"  - Plan: [{variant}] for [{test_file}]")
                evaluation_plan.append((test_file, test_file_path, variant, adapter_path))
            else:
                adapter_name = f"gemma_{ad_name}"
                adapter_path = os.path.join(ADAPTER_BASE_PATH, variant, adapter_name)
                if os.path.exists(adapter_path):
                    print(f"  ✓ Found: [{variant}] adapter for [{test_file}]")
                    evaluation_plan.append((test_file, test_file_path, variant, adapter_path))
                else:
                    print(f"  ⚠️ Missing: [{variant}] adapter for [{test_file}] at {adapter_path}")
    return evaluation_plan


def save_results(results: Dict, file_name: str, adapter_variant: str, adapter_name: str):
    """Save evaluation results to CSV files."""
    output_dir = os.path.join(OUTPUT_FOLDER, adapter_variant)
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(file_name)[0]

    detailed_df = pd.DataFrame(results['detailed_results'])
    detailed_file = os.path.join(output_dir, f"{base_name}_detailed_results.csv")
    detailed_df.to_csv(detailed_file, index=False)

    report_df = pd.DataFrame(results['classification_report']).transpose()
    report_file = os.path.join(output_dir, f"{base_name}_classification_report.csv")
    report_df.to_csv(report_file, index=True)

    cm_df = pd.DataFrame(results['confusion_matrix'],
                         index=['True_Passed', 'True_Failed'],
                         columns=['Pred_Passed', 'Pred_Failed'])
    cm_file = os.path.join(output_dir, f"{base_name}_confusion_matrix.csv")
    cm_df.to_csv(cm_file)
    
    report = results['classification_report']
    summary_data = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'test_file': file_name,
        'adapter_variant': adapter_variant,
        'adapter_name': adapter_name,
        'accuracy_on_valid': results['accuracy'],
        'total_samples': len(results['detailed_results']),
        'valid_samples': results['valid_samples'],
        'error_count': results['error_count'],
        'correct_predictions': sum(r['correct'] for r in results['detailed_results'] if r['prediction'] != 'ERROR'),
        'macro_avg_f1': report.get('macro avg', {}).get('f1-score', 0),
        'weighted_avg_f1': report.get('weighted avg', {}).get('f1-score', 0)
    }
    
    combined_summary_file = os.path.join(OUTPUT_FOLDER, "combined_summary.csv")
    summary_df = pd.DataFrame([summary_data])
    if os.path.exists(combined_summary_file):
        summary_df.to_csv(combined_summary_file, mode='a', header=False, index=False)
    else:
        summary_df.to_csv(combined_summary_file, mode='w', header=True, index=False)
    
    print(f"✓ Results saved for [{adapter_variant}/{file_name}]:")
    print(f"  - Detailed Results: {detailed_file}")
    print(f"  - Report: {report_file}")
    print(f"  - Confusion Matrix: {cm_file}")


def save_inference_details(detailed_results: List[Dict], file_name: str, adapter_variant: str):
    """Save detailed inference results including special tags."""
    output_dir = os.path.join(OUTPUT_FOLDER, adapter_variant)
    os.makedirs(output_dir, exist_ok=True)
    
    base_name = os.path.splitext(file_name)[0]
    inference_file = os.path.join(output_dir, f"{base_name}_inference_details.csv")
    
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
    print(f"  - Appended to combined summary: {os.path.join(OUTPUT_FOLDER, 'combined_summary.csv')}")

# --- REVERTED to single-inference loop ---
def evaluate_model(classifier: GemmaClassifier, test_data: List[Dict], run_name: str, adapter_variant: str) -> Dict:
    """Evaluate the model on test data, one sample at a time."""
    detailed_results = []
    valid_predictions, valid_ground_truth = [], []
    error_count = 0

    print(f"Evaluating {len(test_data)} test samples (one by one)...")
    for item in tqdm(test_data, desc=f"Testing {run_name}"):
        messages = item['messages']
        gt_label = item['gt_label']
        
        classification_output = classifier.classify(messages, adapter_variant)
        prediction = classification_output['label']

        detailed_results.append({
            'statement': messages[0]['content'],
            'ground_truth': gt_label,
            'prediction': prediction,
            'correct': prediction == gt_label,
            'thinking_log': classification_output['thinking'],
            'explanation_log': classification_output['explanation'],
            'line_number': item['line_number']
        })

        if prediction != "ERROR":
            valid_predictions.append(prediction)
            valid_ground_truth.append(gt_label)
        else:
            error_count += 1

    if valid_predictions:
        accuracy = accuracy_score(valid_ground_truth, valid_predictions)
        report = classification_report(
            valid_ground_truth, valid_predictions,
            output_dict=True, zero_division=0, labels=['Passed', 'Failed']
        )
        cm = confusion_matrix(valid_ground_truth, valid_predictions, labels=['Passed', 'Failed'])
    else:
        print("⚠️ All predictions resulted in ERROR. Cannot calculate metrics.")
        accuracy, report, cm = 0.0, {}, [[0, 0], [0, 0]]

    return {
        'accuracy': accuracy,
        'classification_report': report,
        'confusion_matrix': cm,
        'detailed_results': detailed_results,
        'error_count': error_count,
        'valid_samples': len(valid_predictions)
    }

# ... (main function is the same as the last corrected version) ...
def main():
    """Main function to run all planned tests."""
    print("🚀 Starting model evaluation with single-inference compilation...")
    evaluation_plan = create_evaluation_plan()
    if not evaluation_plan:
        print("No evaluation tasks found. Check your test data and adapter paths.")
        return
    
    loaded_data_cache = {}
    current_adapter_path = None
    classifier = None

    for test_file, test_file_path, adapter_variant, adapter_path in evaluation_plan:
        print(f"\n{'='*80}")
        print(f"Test File:       {test_file}")
        print(f"Adapter Variant: {adapter_variant}")
        print(f"Adapter Path:    {adapter_path or 'N/A (Base Model)'}")
        print(f"{'='*80}")
        
        if classifier is None or adapter_path != current_adapter_path:
            if classifier is not None:
                print("Switching models. Deleting old classifier...")
                del classifier
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            
            # The __init__ method now handles loading and compiling
            classifier = GemmaClassifier(BASE_MODEL, adapter_path)
            current_adapter_path = adapter_path

        if test_file_path not in loaded_data_cache:
            print(f"Loading test data from {test_file_path}...")
            test_data = load_test_data(test_file_path)
            if not test_data:
                print(f"⚠️ No valid data in {test_file}, skipping.")
                continue
            loaded_data_cache[test_file_path] = test_data
            print(f"Loaded {len(test_data)} test samples.")
        
        test_data = loaded_data_cache[test_file_path]
        
        run_name = f"{adapter_variant}_{os.path.splitext(test_file)[0]}"
        results = evaluate_model(classifier, test_data, run_name, adapter_variant)
        
        adapter_name = os.path.basename(adapter_path) if adapter_path else "base_model"
        save_results(results, test_file, adapter_variant, adapter_name)
        save_inference_details(results['detailed_results'], test_file, adapter_variant)

        print(f"\n📊 Quick Summary for [{run_name}]:")
        print(f"   Accuracy (on valid samples): {results['accuracy']:.4f}")
        # ... rest of summary printout ...

    print(f"\n🎉 Evaluation complete! All results saved in the '{OUTPUT_FOLDER}' folder.")

if __name__ == "__main__":
    main()