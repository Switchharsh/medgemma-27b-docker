# MedGemma 27B-IT Docker Setup

## Overview
MedGemma is Google's medical language model based on Gemma architecture, fine-tuned for medical Q&A and text generation.

**Model**: `google/medgemma-27b-it`
- **Size**: 27B parameters (instruction-tuned)
- **Type**: Text-only medical LLM
- **Use Cases**: Medical Q&A, clinical note generation, medical reasoning
- **License**: Gemma Terms of Use

## Setup

### 1. Environment Setup
```bash
conda create -n medgemma-env python=3.10 -y
conda activate medgemma-env
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install transformers accelerate sentencepiece
```

### 2. Download Model
```bash
export HF_HOME=/vol/ideadata/ac54awik/.cache/huggingface
huggingface-cli login
huggingface-cli download google/medgemma-27b-it --local-dir work_dirs/medgemma-27b-it
```

### 3. Test Inference
```bash
cd /vol/ideadata/ac54awik/medgemma-27b-docker
python scripts/test_inference.py
```

## Usage

### Basic Medical Q&A
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model_path = "work_dirs/medgemma-27b-it"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="auto",
    torch_dtype=torch.float16
)

prompt = "What are the symptoms of pneumonia?"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=256)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Docker
Coming soon - containerized deployment

## Notes
- Larger model (27B) - better performance, higher memory requirements
- Expect ~54GB VRAM in fp16 (may need multi-GPU or quantization)
- Superior medical reasoning compared to 4B variant
- Requires HuggingFace authentication for download
