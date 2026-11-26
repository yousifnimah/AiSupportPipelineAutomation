# AI-Powered Support Pipeline Automation

A notebook-based LLM pipeline for analyzing Iraqi Arabic customer support conversations, classifying tickets, extracting relevant information, assigning priorities, and assisting human support teams with ticket routing and report drafting.

## Features

- Multi-message ticket analysis in Iraqi Arabic.
- Eight support ticket categories and three priority levels.
- Structured JSON extraction of transaction and account information.
- QLoRA fine-tuning of Qwen2.5-3B-Instruct with 4-bit NF4 quantization.
- Category confidence scoring using model token probabilities rather than self-reported confidence.
- Schema validation, retry handling, and confidence-based escalation for human review.
- Rule-based department selection and Arabic internal report generation.

## Pipeline

```mermaid
flowchart TD
    A[Iraqi Arabic conversation] --> B[Validate and order messages]
    B --> C[Fine-tuned Qwen model]
    C --> D[Category probability scoring]
    C --> E[Structured JSON generation]
    D --> F[Confidence and consistency checks]
    E --> F
    F --> G{Validation and thresholds passed?}
    G -->|No| H[Human review]
    G -->|Yes| I[Select department]
    I --> J[Generate Arabic draft report]
    J --> K[Support agent review]
```

## Supported Categories

| Category | Department |
| --- | --- |
| `failed_transfer` | Payment |
| `wrong_recipient` | Payment |
| `payment_pending` | Payment |
| `login_problem` | Technical |
| `card_issue` | Account |
| `account_issue` | Account |
| `agent_dispute` | Driver |
| `other` | Technical |

Priority levels: `high`, `medium`, and `low`.

## Dataset

The notebook uses `data/iraqi_support_dataset_3000.json`, containing 3,000 labeled support tickets. Each record includes a conversation, category, priority, and expected extracted entities.

| Split | Tickets | Percentage |
| --- | ---: | ---: |
| Training | 2,100 | 70% |
| Testing | 765 | 25.5% |
| Validation | 135 | 4.5% |
| Total | 3,000 | 100% |

Each training ticket is represented using two tasks: structured ticket analysis and category-label prediction. The notebook splits records by their existing order; it does not demonstrate randomized or stratified splitting.

## Model and Training

| Parameter | Configuration |
| --- | --- |
| Base model | Qwen/Qwen2.5-3B-Instruct |
| Fine-tuning | QLoRA / PEFT |
| Quantization | 4-bit NF4, double quantization |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| LoRA dropout | 0.05 |
| Epochs | 2 |
| Batch size | 1 |
| Gradient accumulation | 8 |
| Learning rate | 2e-4 |
| Maximum sequence length | 2,048 tokens |
| Random seed | 42 |

Training masks prompt tokens from the loss, so optimization targets the assistant's structured output or category label. The best checkpoint is selected using validation loss.

### Recorded training results

The notebook records the following losses on an NVIDIA GeForce RTX 5060:

| Epoch | Training loss | Validation loss |
| --- | ---: | ---: |
| 1 | 0.003642 | 0.009203 |
| 2 | 0.001732 | 0.015137 |

The lower validation loss occurs at epoch 1. The increase at epoch 2 suggests possible overfitting. The notebook also evaluates 765 test tickets and produces category and priority confusion matrices. These training losses are not classification accuracy.

## Confidence and Human Escalation

Category confidence is estimated by normalizing model scores over the allowed category labels. The pipeline also checks the total probability mass assigned to those labels as a prompt-adherence signal. The initial confidence and label-mass thresholds are 0.75 and 0.50, respectively; these are provisional rather than calibrated guarantees.

Tickets are flagged for review when input is invalid or too long, structured generation fails validation, the generated category conflicts with the separately scored category, or confidence checks fail. Invalid JSON generation is retried once. Ticket text is treated as untrusted input in the classification prompts; this is a mitigation, not a guarantee against prompt injection.

## Example

Illustrative input:

```json
[
  {"seq": 0, "text": "حولت 25000 دينار والفلوس ما وصلت"}
]
```

Illustrative structured output (not a measured model prediction):

```json
{
  "category": "failed_transfer",
  "priority": "medium",
  "entities": {
    "amount": 25000,
    "transaction_id": null,
    "recipient": null,
    "account_id": null,
    "date": null
  }
}
```

The prediction wrapper additionally returns confidence, category probabilities, label mass, and escalation metadata. Missing information should remain `null`. For accepted tickets, the report generator drafts an Arabic case summary and suggested action for internal support staff, rather than sending a final response to the customer.

## Getting Started

```bash
git clone https://github.com/yousifnimah/Hackathon-SupportPipelineAutomation.git
cd Hackathon-SupportPipelineAutomation
python -m venv .venv
source .venv/bin/activate
pip install torch transformers peft accelerate bitsandbytes python-dotenv scikit-learn matplotlib pandas jupyter
```

Use a CUDA-compatible PyTorch installation for 4-bit QLoRA training. The notebook also selects MPS or CPU for non-quantized execution, depending on availability.

Create a `.env` file:

```dotenv
MODEL_NAME=Qwen/Qwen2.5-3B-Instruct
ADAPTER_PATH=./qwen-support-adapter
LOCAL_FILES_ONLY=0
USE_4BIT=1
QWEN_TUNED=0
MAX_SEQUENCE_LENGTH=2048
RANDOM_SEED=42
EPOCHS=2
BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=8
LEARNING_RATE=2e-4
```

Open the notebook:

```bash
jupyter notebook llm.ipynb
```

Ensure the dataset is available at the expected path. For training, load the base model without an existing adapter and provide an output directory to `train_qlora`. The notebook clears `ADAPTER_PATH` when `QWEN_TUNED=0`, so explicitly set `outputDir = './qwen-support-adapter'` in the training cell before running it. Execute the required prompt-building and tokenization helper definitions before training if starting from a fresh kernel. For inference with a saved adapter, set `QWEN_TUNED=1`, reload the model, and skip the training cell.

After initialization, use `predict_ticket(messages)` to analyze a conversation, `select_department(category)` to obtain its department, and `generate_draft_report(messages, prediction)` to prepare a report for non-escalated tickets.

## Project Status

This repository documents an experimental support automation pipeline implemented in a Jupyter notebook. Production API deployment, operational ticket dispatch, confidence calibration, and independent real-world validation are outside the scope demonstrated here. Human review remains important, particularly for financial and account-related complaints.

## Author

Yousif N. Abbas — [GitHub](https://github.com/yousifnimah) · [Website](https://yousif.app)
