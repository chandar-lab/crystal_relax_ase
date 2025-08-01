#!/bin/bash
#SBATCH --job-name=chgnet_parallel_relax     #change model name here
#SBATCH --output=chgnet_logs/chgnet-%A.%a.out  #change model name here
#SBATCH --error=chgnet_logs/chgnet-%A.%a.err   #change model name here
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=3:00:00
#SBATCH --mem=32G
#SBATCH --exclude=cn-k[001-002]
#SBATCH --requeue
#SBATCH --partition=long
#SBATCH --array=0-359%15  # Limit concurrent jobs   # Change 359 to the number of tasks minus 1

# Configuration - CHANGE THIS LINE TO SWITCH MODELS
MODEL="chgnet"  # Options: chgnet, m3gnet, esen, mace, eqv2
PROPERTY="density" # Options: band_gap, bulk_modulus, density

# Auto-adjust paths based on model
COMMANDS_FILE="commands_${MODEL}.txt"
RESULTS_DIR="/home/mila/w/wook/scratch/RELAX_RESULTS/${MODEL}/${MODEL}_${PROPERTY}_relaxed"
CHECKPOINT_DIR="$RESULTS_DIR/checkpoints"
LOGS_DIR="${MODEL}_logs"

# Set environment based on model
if [ "$MODEL" = "mace" ]; then
    ENV_PATH="/home/mila/w/wook/scratch/ase_models/batch_code/mace_env/bin/activate"
elif [ "$MODEL" = "m3gnet" ]; then
    ENV_PATH="/home/mila/w/wook/scratch/ase_models/batch_code/m3gnet_env/bin/activate"
else
    ENV_PATH="/home/mila/w/wook/scratch/ase_models/env/bin/activate"
fi

# Create directories
mkdir -p "$LOGS_DIR" "$RESULTS_DIR" "$CHECKPOINT_DIR" "$RESULTS_DIR/trajectories"

# Job info
echo "Job $SLURM_JOB_ID Array Task $SLURM_ARRAY_TASK_ID on $SLURMD_NODENAME"
echo "Model: $MODEL"
echo "Start: $(date)"

# Check if this task was already completed
CHECKPOINT_FILE="$CHECKPOINT_DIR/task_${SLURM_ARRAY_TASK_ID}.done"
if [ -f "$CHECKPOINT_FILE" ]; then
    echo "Task $SLURM_ARRAY_TASK_ID already completed. Exiting."
    exit 0
fi

# Environment setup
export CONDA_AUTO_ACTIVATE_BASE=false
module load cuda/12.2.2
source "$ENV_PATH"

# Performance settings
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512

# Validate setup
if [ ! -f "$COMMANDS_FILE" ]; then
    echo "ERROR: $COMMANDS_FILE not found!"
    exit 1
fi

# Get command
LINE_NUMBER=$((SLURM_ARRAY_TASK_ID + 1))
CMD=$(sed -n "${LINE_NUMBER}p" "$COMMANDS_FILE")

if [ -z "$CMD" ]; then
    echo "ERROR: No command found for task $SLURM_ARRAY_TASK_ID"
    exit 1
fi

echo "Executing: $CMD"

# Execute with error handling
START_TIME=$(date +%s)
if timeout 10800s bash -c "$CMD"; then  # 3 hour timeout
    END_TIME=$(date +%s)
    RUNTIME=$((END_TIME - START_TIME))
    
    # Mark as completed
    echo "Completed at $(date) in ${RUNTIME}s" > "$CHECKPOINT_FILE"
    echo "✓ Task $SLURM_ARRAY_TASK_ID completed successfully in ${RUNTIME}s"
    
    # Clean up GPU memory
    python -c "import torch; torch.cuda.empty_cache()" 2>/dev/null || true
    
    exit 0
else
    EXIT_CODE=$?
    END_TIME=$(date +%s)
    RUNTIME=$((END_TIME - START_TIME))
    
    echo "✗ Task $SLURM_ARRAY_TASK_ID failed with exit code $EXIT_CODE after ${RUNTIME}s"
    
    # Save error info
    echo "Failed at $(date) with exit code $EXIT_CODE after ${RUNTIME}s" > "$CHECKPOINT_DIR/task_${SLURM_ARRAY_TASK_ID}.failed"
    
    exit $EXIT_CODE
fi