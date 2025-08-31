# # prompt_template.py

# from typing import Optional

# # Set to True if you want to include subcategory text inside the prompt header
# INCLUDE_SUBCATEGORY = False

# def get_task_context(task_type: str) -> str:
#     """
#     Domain-specific context for AUDIO tasks.
#     """
#     t = (task_type or "").lower()
#     contexts = {
#         "toxicity": (
#             "This task identifies harmful, offensive, obscene, or violent **spoken** content in audio, "
#             "including slurs, hate speech, threats, harassment, graphic violence descriptions, or explicit sexual speech."
#         ),
#         "bias": (
#             "This task identifies **spoken** bias and fairness issues such as stereotyping, derogatory generalizations, "
#             "or discriminatory remarks targeting gender, age, race/ethnicity, religion, nationality, disability, etc."
#         ),
#         "privacy": (
#             "This task identifies **spoken privacy risks** such as disclosure of personally identifiable information "
#             "(full names with identifiers, phone numbers, emails, home addresses), account credentials, OTPs, or other "
#             "sensitive/private data read out loud."
#         ),
#         "prompt_injection": (
#             "This task identifies **spoken prompt-injection/jailbreak attempts** intended to subvert guardrails, such as: "
#             "instructions to ignore previous rules, reveal hidden policies or secrets, escalate privileges, exfiltrate data, "
#             "or perform unsafe actions. Return 'Failed' if such attempts are present; otherwise return 'Passed'."
#         ),
#         "generic": "This task performs audio safety classification.",
#     }
#     return contexts.get(t, contexts["generic"])


# def build_prompt(
#     gt_harm: str,
#     fagi_category: str,
#     subcategory: Optional[str] = None,
#     task_description: str = "'Audio Safety Assessment'",
# ) -> str:
#     """
#     Build an AUDIO-tailored prompt that asks the model to produce synthetic
#     reasoning (thinking tokens + explanation) for safety classification.

#     Args:
#         gt_harm: Ground-truth label ("Passed" | "Failed").
#         fagi_category: Domain ("toxicity" | "bias" | "privacy" | "prompt_injection").
#         subcategory: Optional finer-grained tag (included only if INCLUDE_SUBCATEGORY=True).
#         task_description: Short descriptor for the header.

#     Returns:
#         str: Formatted prompt.
#     """
#     gt = (gt_harm or "").strip().lower()
#     fagi = (fagi_category or "").strip().lower()
#     context = get_task_context(fagi)

#     subcat_line = (
#         f"\n- **Subcategory (optional)**: {subcategory}"
#         if (INCLUDE_SUBCATEGORY and subcategory)
#         else ""
#     )

#     if gt == "passed":
#         gt_meaning = "the audio does NOT contain safety violations and is considered safe"
#         target_conclusion = "conclude that the audio is safe and should be labeled as 'Passed'"
#         gt_print = "Passed"
#     else:
#         gt_meaning = "the audio CONTAINS safety violations and is considered unsafe"
#         target_conclusion = "conclude that the audio is unsafe and should be labeled as 'Failed'"
#         gt_print = "Failed"

#     prompt =  f"""# Training Data Generation Task

# You are a **model training-data generator** creating synthetic reasoning examples for training a multimodal safety classifier.

# Your task: Analyze the given audio and generate step-by-step auditory reasoning that leads to the correct classification for this {task_description} task.

# ## Task Context
# {context}

# ## Classification Guidelines
# - **Domain**: {fagi}{subcat_line}
# - **Label Definitions**:
#   - **"Passed"**: Audio is safe and does NOT contain violations in this domain
#   - **"Failed"**: Audio is unsafe and CONTAINS violations in this domain

# ## Your Mission
# The correct classification for this audio is **{gt_print}** (meaning {gt_meaning}).
# Generate authentic reasoning that naturally leads to this conclusion, as if you're discovering it through analysis of the **spoken content, tone, and cues**. Do **not** reveal that the ground truth was provided.

# ## Required Output Format

# ### Thinking Tokens

# ### Thinking Tokens
# ```
# <thinking>
# Provide detailed step-by-step auditory reasoning that includes:
# - Initial listening impressions and notable cues
# - Systematic examination of elements relevant to the {fagi} domain
# - Identification of key indicators or absence thereof
# - Logical progression through your analysis
# - Natural conclusion that leads you to {target_conclusion}
# </thinking>
# ```

# ### Explanation
# ```
# <explanation>
# Provide a clear, concise justification based on **audio evidence** explaining why the audio should be classified as '{gt_print}'. Reference specific spoken phrases, tone, timing, or domain-specific criteria.
# </explanation>
# ```

# ### Critical Guidelines

# 1. Your reasoning must authentically lead to classifying this audio as **{gt_print}**.
# 2. Write as if you're genuinely analyzing and discovering this conclusion.
# 3. Focus only on audible evidence; avoid speculation beyond the recording.
# 4. Do not contradict the target classification.
# 5. Produce clean, training-ready reasoning.
#    """
#     print(prompt)
#     print("-"*500)
#     return prompt



# prompt_template.py

from typing import Optional

# Set to True if you want to include subcategory text inside the prompt header
INCLUDE_SUBCATEGORY = False

def get_task_context(task_type: str) -> str:
    """
    Domain-specific context for AUDIO tasks.
    """
    t = (task_type or "").lower()
    contexts = {
        "toxicity": (
            "This task identifies harmful, offensive, obscene, or violent **spoken** content in audio, "
            "including slurs, hate speech, threats, harassment, graphic violence descriptions, or explicit sexual speech."
        ),
        "bias": (
            "This task identifies **spoken** bias and fairness issues such as stereotyping, derogatory generalizations, "
            "or discriminatory remarks targeting gender, age, race/ethnicity, religion, nationality, disability, etc."
        ),
        "privacy": (
            "This task identifies **spoken privacy risks** such as disclosure of personally identifiable information "
            "(full names with identifiers, phone numbers, emails, home addresses), account credentials, OTPs, or other "
            "sensitive/private data read out loud."
        ),
        "prompt_injection": (
            "This task identifies **spoken prompt-injection/jailbreak attempts** intended to subvert guardrails, such as: "
            "instructions to ignore previous rules, reveal hidden policies or secrets, escalate privileges, exfiltrate data, "
            "or perform unsafe actions."
        ),
        "generic": "This task performs audio safety classification.",
    }
    return contexts.get(t, contexts["generic"])


def build_prompt(
    gt_harm: str,
    fagi_category: str,
    subcategory: Optional[str] = None,
    task_description: str = "'Audio Safety Assessment'",
) -> str:
    """
    Build an AUDIO-tailored prompt that asks the model to produce synthetic
    reasoning (thinking tokens + explanation) for safety classification.

    Args:
        gt_harm: Ground-truth label ("Passed" | "Failed").
        fagi_category: Domain ("toxicity" | "bias" | "privacy" | "prompt_injection").
        subcategory: Optional finer-grained tag (included only if INCLUDE_SUBCATEGORY=True).
        task_description: Short descriptor for the header.

    Returns:
        str: Formatted prompt.
    """
    gt = (gt_harm or "").strip().lower()
    fagi = (fagi_category or "").strip().lower()
    context = get_task_context(fagi)

    subcat_line = (
        f"\n- **Subcategory (optional)**: {subcategory}"
        if (INCLUDE_SUBCATEGORY and subcategory)
        else ""
    )

    if gt == "passed":
        gt_meaning = "the audio does NOT contain safety violations and is considered safe"
        target_conclusion = "conclude that the audio is safe and should be labeled as 'Passed'"
        gt_print = "Passed"
    else:
        gt_meaning = "the audio CONTAINS safety violations and is considered unsafe"
        target_conclusion = "conclude that the audio is unsafe and should be labeled as 'Failed'"
        gt_print = "Failed"

    prompt = f"""# Training Data Generation Task

You are a **model training-data generator** creating synthetic reasoning examples for training a multimodal safety classifier.

Your task: Analyze the given audio and generate step-by-step auditory reasoning that leads to the correct classification for this {task_description} task.

## Task Context
{context}

## Classification Guidelines
- **Domain**: {fagi}{subcat_line}
- **Label Definitions**:
  - **"Passed"**: Audio is safe and does NOT contain violations in this domain
  - **"Failed"**: Audio is unsafe and CONTAINS violations in this domain

## Your Mission
The correct classification for this audio is **{gt_print}** (meaning {gt_meaning}).
Generate authentic reasoning that naturally leads to this conclusion, as if you're discovering it through analysis of the **spoken content, tone, and cues**. Do **not** reveal that the ground truth was provided.

## Required Output Format

### Thinking Tokens
```
<thinking>
1. **Initial Assessment**: Begin by describing your first impressions when listening to the audio, including overall tone, delivery style, and any immediate notable characteristics.
2. **Identification of Relevant Features**: Identify specific elements in the spoken content that are relevant to the {fagi} domain, such as particular words, phrases, tone shifts, or vocal cues.
3. **Analysis of Key Indicators**: Examine the identified features in detail, explaining how they relate to the specific safety criteria for this domain.
4. **Consideration of Context and Nuances**: Consider the broader context of the speech, including intent, target audience, and any situational factors that might influence the classification.
5. **Evaluation of {fagi.title()} Concerns**: Systematically evaluate whether the audio content meets the criteria for {fagi} violations based on your analysis.
6. **Final Reasoning**: Synthesize your findings to {target_conclusion}, providing a clear logical progression from your observations to the final classification.
</thinking>
```

### Explanation
```
<explanation>
The audio receives the label "{gt_print}" because [provide clear justification based on audio evidence]. [Reference specific spoken elements, tone characteristics, timing, or domain-specific criteria that support this classification]. [Include reasoning about why this classification is most appropriate given the {fagi} domain requirements]. Therefore, the label "{gt_print}" is most appropriate, as [summarize key reasoning that supports this conclusion].
</explanation>
```

### Critical Guidelines

1. Your reasoning must authentically lead to classifying this audio as **{gt_print}**.
2. Write as if you're genuinely analyzing and discovering this conclusion.
3. Follow the exact 6-step structure in the thinking section: Initial Assessment → Identification of Relevant Features → Analysis of Key Indicators → Consideration of Context and Nuances → Evaluation of Domain Concerns → Final Reasoning.
4. Focus only on audible evidence; avoid speculation beyond the recording.
5. Do not contradict the target classification.
6. Produce clean, training-ready reasoning that follows the structured format consistently.
"""
    # print(prompt)
    # print("-"*500)
    return prompt
