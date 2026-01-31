#!/bin/bash
# Setup script for MedGemma 27B-IT

# Activate conda environment
conda activate /vol/ideadata/ac54awik/medm-vl-env  # Reuse existing env

# Set cache directories
export HF_HOME=/vol/ideadata/ac54awik/.cache/huggingface
export TRANSFORMERS_CACHE=/vol/ideadata/ac54awik/.cache/huggingface
export MPLCONFIGDIR=/vol/ideadata/ac54awik/.cache/matplotlib

# Create work_dirs if not exists
mkdir -p work_dirs

# Download model (requires HF login)
echo "Downloading MedGemma 27B-IT model..."
echo "Note: You may need to run 'huggingface-cli login' first"
echo "Warning: This is a large model (~54GB in fp16)"
huggingface-cli download google/medgemma-27b-it --local-dir work_dirs/medgemma-27b-it

# Test inference
echo "Running test inference..."
cd /vol/ideadata/ac54awik/medgemma-27b-docker
python scripts/test_inference.py
