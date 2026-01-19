#!/bin/bash

# Configuration for llama.cpp server on a 24GB VRAM GPU (e.g., RTX 3090/4090)

# Path to your llama.cpp server executable
SERVER_PATH="./llama-server"

# Model path - Update this to point to your model file
MODEL_PATH="./models/your-model.gguf"

# Hardware parameters
# -ngl 99: Offload all layers to GPU (ensures max speed)
# -c 8192: Context size (adjust based on model support and memory usage, 8k is safe for 24GB with 7B-13B models)
# -b 512: Batch size for prompt processing
# -t 8: Number of threads (usually set to physical core count)
GPU_LAYERS=99
CONTEXT_SIZE=8192
BATCH_SIZE=512
THREADS=8

# Server parameters
HOST="127.0.0.1"
PORT=1234

# Check if server executable exists
if [ ! -f "$SERVER_PATH" ]; then
    echo "Error: llama-server executable not found at $SERVER_PATH"
    echo "Please build llama.cpp or adjust the SERVER_PATH in this script."
    exit 1
fi

echo "Starting llama.cpp server..."
echo "Model: $MODEL_PATH"
echo "GPU Layers: $GPU_LAYERS"
echo "Context: $CONTEXT_SIZE"

$SERVER_PATH \
    -m "$MODEL_PATH" \
    -ngl $GPU_LAYERS \
    -c $CONTEXT_SIZE \
    -b $BATCH_SIZE \
    -t $THREADS \
    --host $HOST \
    --port $PORT \
    --n-predict -1 \
    --cache-type-k f16 \
    --cache-type-v f16
