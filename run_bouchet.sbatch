#!/bin/bash
#SBATCH --job-name=nanogpt_train
#SBATCH --partition=gpu_h200
#SBATCH --account=pi_yc2299
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus=4
#SBATCH --cpus-per-task=8
#SBATCH --time=01:00:00
#SBATCH --mem=128G
#SBATCH --output=logs/train_%j.out
#SBATCH --error=logs/train_%j.err

# Yale Bouchet Cluster - NanoGPT Training Script
# Optimized for 4x H200 GPUs
# Expected runtime: ~5-6 minutes for small GPT training

echo "========================================="
echo "Job started at: $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "========================================="

# Load required modules
module purge
# module load CUDA/12.6  # Adjust version if needed
# module load Python/3.10  # Adjust version if needed
module load uv

# Display loaded modules for debugging
echo "Loaded modules:"
module list

# Activate your Python environment if needed
# Uncomment and modify if you're using a virtual environment or conda
# source /path/to/your/venv/bin/activate
# OR

uv sync
source .venv/bin/activate


# Verify Python and PyTorch installation
echo ""
echo "Python version:"
python --version
echo ""
echo "PyTorch version and CUDA availability:"
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda}'); print(f'Number of GPUs: {torch.cuda.device_count()}')"
echo ""

# Set environment variables
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Optional: Set data path if your data is stored elsewhere
# export DATA_PATH=/path/to/your/data

# Create logs directory if it doesn't exist
mkdir -p logs

# Display GPU information
echo "GPU Information:"
nvidia-smi
echo ""

# Start training
echo "========================================="
echo "Starting training with 4 GPUs..."
echo "Note: Training will use 2x gradient accumulation"
echo "to compensate for fewer GPUs (4 instead of 8)"
echo "========================================="

# Run the training script with torchrun
# Note: Using 4 GPUs instead of 8 will automatically adjust gradient accumulation
torchrun --standalone --nproc_per_node=4 train_gpt.py

# Capture exit status
EXIT_STATUS=$?

echo ""
echo "========================================="
echo "Training completed with exit status: $EXIT_STATUS"
echo "Job ended at: $(date)"
echo "========================================="

# Optional: Send notification or post-processing
if [ $EXIT_STATUS -eq 0 ]; then
    echo "Training completed successfully!"
    # Uncomment to send email notification
    # echo "Training job $SLURM_JOB_ID completed successfully" | mail -s "NanoGPT Training Complete" your.email@yale.edu
else
    echo "Training failed with exit status: $EXIT_STATUS"
    # Uncomment to send email notification
    # echo "Training job $SLURM_JOB_ID failed with exit status $EXIT_STATUS" | mail -s "NanoGPT Training Failed" your.email@yale.edu
fi

exit $EXIT_STATUS
