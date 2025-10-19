# Running NanoGPT Training on Yale Bouchet Cluster

This guide provides instructions for running the NanoGPT training script on Yale's Bouchet cluster with H200 GPUs.

## Quick Start

```bash
# 1. Clone and setup
git clone https://github.com/KellerJordan/modded-nanogpt.git
cd modded-nanogpt

# 2. Setup Python environment (if not already done)
module load Python/3.10
pip install -r requirements.txt
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --upgrade

# 3. Download training data (first time only)
python data/cached_fineweb10B.py 9

# 4. Submit job using helper script
./submit_bouchet.sh

# OR submit directly
sbatch run_bouchet.sbatch
```

## Cluster Configuration

- **Partition**: `gpu_h200`
- **GPUs**: 4x NVIDIA H200 per node
- **Memory**: 200GB RAM
- **Expected Runtime**: ~5-6 minutes for small GPT training
- **Gradient Accumulation**: Automatically set to 2x (to compensate for 4 GPUs instead of 8)

## File Overview

### `run_bouchet.sbatch`
Main SLURM batch script with the following configuration:
- 1 node, 4 H200 GPUs
- 8 CPUs per task
- 1 hour time limit
- 200GB memory
- Logs saved to `logs/train_<job_id>.out` and `logs/train_<job_id>.err`

### `submit_bouchet.sh`
Helper script that:
- Performs pre-flight checks (data files, Python environment, etc.)
- Shows current queue status
- Prompts for confirmation before submission
- Provides useful commands for monitoring
- Optionally tails the log file

## Environment Setup

### Option 1: Using System Python with Modules (Recommended)

```bash
module load CUDA/12.6
module load Python/3.10

# Install dependencies in your user space
pip install --user -r requirements.txt
pip install --user --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --upgrade
```

### Option 2: Using Conda/Virtual Environment

If you prefer using a conda environment:

```bash
# Create environment
conda create -n nanogpt python=3.10
conda activate nanogpt

# Install dependencies
pip install -r requirements.txt
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --upgrade

# Update run_bouchet.sbatch to activate your environment
# Uncomment and modify the conda activate line in the script
```

### Option 3: Using Python Virtual Environment

```bash
# Create virtual environment
python -m venv ~/venvs/nanogpt
source ~/venvs/nanogpt/bin/activate

# Install dependencies
pip install -r requirements.txt
pip install --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --upgrade

# Update run_bouchet.sbatch to activate your environment
# Uncomment and modify the source line in the script
```

## Data Setup

### Download Data

The training requires FineWeb dataset. Download it with:

```bash
# Download first 900M tokens (recommended for testing)
python data/cached_fineweb10B.py 9

# Or download all 10B tokens (for full training)
python data/cached_fineweb10B.py 100
```

This will create:
- `data/fineweb10B/fineweb_train_*.bin` - Training data
- `data/fineweb10B/fineweb_val_*.bin` - Validation data

### Custom Data Location

If you want to store data elsewhere:

```bash
# Set DATA_PATH in run_bouchet.sbatch
export DATA_PATH=/path/to/your/data

# Or create symbolic link
ln -s /path/to/your/data/fineweb10B data/fineweb10B
```

## Submitting Jobs

### Using Helper Script (Recommended)

```bash
./submit_bouchet.sh
```

The helper script will:
1. Check if all required files exist
2. Verify data is downloaded
3. Show current queue status
4. Submit the job
5. Display useful monitoring commands
6. Optionally monitor output in real-time

### Direct Submission

```bash
sbatch run_bouchet.sbatch
```

## Monitoring Your Job

### Check Job Status

```bash
# View your jobs
squeue -u $USER

# View specific job
squeue -j <job_id>

# Detailed job info
scontrol show job <job_id>
```

### View Output

```bash
# Real-time monitoring
tail -f logs/train_<job_id>.out

# View errors
tail -f logs/train_<job_id>.err

# Check completed job output
cat logs/train_<job_id>.out
```

### Check GPU Utilization

```bash
# If job is running, ssh to the node
ssh <node_name>
nvidia-smi

# Or use srun
srun --jobid=<job_id> nvidia-smi
```

## Managing Jobs

```bash
# Cancel a job
scancel <job_id>

# Cancel all your jobs
scancel -u $USER

# Hold a job (prevent it from starting)
scontrol hold <job_id>

# Release a held job
scontrol release <job_id>
```

## Understanding Output

### Training Progress

The output will show:
```
step:1/2330 train_time:XXXms step_avg:XXms
step:2/2330 train_time:XXXms step_avg:XXms
...
step:250/2330 val_loss:X.XXXX train_time:XXXXXms step_avg:XXms
```

- **step**: Current iteration / Total iterations
- **train_time**: Total training time so far
- **step_avg**: Average time per step
- **val_loss**: Validation loss (shown every 250 steps)

### Target Metrics

- **Goal**: Achieve validation loss ≤ 3.28
- **Training tokens**: ~0.73B tokens
- **Expected final validation loss**: ~3.26-3.28

### Log Files

All training logs are saved to:
- `logs/<run_id>.txt` - Detailed training log with full code and metrics
- `logs/train_<job_id>.out` - SLURM stdout
- `logs/train_<job_id>.err` - SLURM stderr

## Customizing Training

### Adjusting Resources

Edit `run_bouchet.sbatch`:

```bash
#SBATCH --time=02:00:00        # Increase time limit
#SBATCH --mem=400G             # Increase memory
#SBATCH --cpus-per-task=16     # More CPUs
```

### Training Parameters

To modify training parameters, you can edit `train_gpt.py` or override them:

Key parameters in `train_gpt.py` (lines 1237-1260):
- `train_batch_size`: Total batch size across all GPUs
- `train_max_seq_len`: Maximum sequence length
- `num_iterations`: Total training steps
- `val_loss_every`: Validation frequency

### Running on Different GPU Counts

The code automatically adjusts gradient accumulation based on GPU count:

```bash
# For 8 GPUs (if you have access to 2 nodes)
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
torchrun --nnodes=2 --nproc_per_node=4 train_gpt.py

# For 2 GPUs
#SBATCH --gpus-per-node=2
torchrun --standalone --nproc_per_node=2 train_gpt.py

# For 1 GPU
#SBATCH --gpus-per-node=1
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

## Troubleshooting

### Job Won't Start

```bash
# Check queue and reason
squeue -u $USER -o "%.18i %.9P %.8j %.8u %.2t %.10M %.10L %.6D %R"

# Common reasons:
# - Priority: Other jobs have higher priority
# - Resources: Not enough GPUs available
# - QOSMaxGresPerUser: GPU quota exceeded
```

### Out of Memory

If you get CUDA OOM errors:
1. Reduce batch size in `train_gpt.py`
2. Reduce sequence length
3. Request more memory in SBATCH script

### Module Not Found

```bash
# List available modules
module avail

# Load correct versions
module load CUDA/12.6
module load Python/3.10
```

### NCCL Errors

If you see NCCL timeout or initialization errors:
```bash
# Add to run_bouchet.sbatch
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1  # Disable InfiniBand if causing issues
```

### Compilation Takes Too Long

First run will compile kernels (~7 minutes). This is normal and only happens once.

```bash
# Check if compilation is happening
tail -f logs/train_<job_id>.out | grep -i compil
```

## Performance Notes

### Expected Timings with 4 H200 GPUs

- **Kernel warmup**: ~30 steps (untimed)
- **Training time**: ~5-6 minutes
- **Step average**: ~130-160ms per step
- **Validation**: Every 250 steps

### Comparison to 8 GPUs

- 4 GPUs use 2x gradient accumulation
- Slightly slower per-step (due to less parallelism)
- Same final model quality
- ~2x longer total training time

### H200 vs H100

H200 GPUs have:
- More memory (141GB vs 80GB)
- Higher memory bandwidth
- Should be slightly faster than H100s

## Additional Resources

- Main README: [README.md](README.md)
- Training script: [train_gpt.py](train_gpt.py)
- Run script: [run.sh](run.sh) (original 8-GPU version)
- Requirements: [requirements.txt](requirements.txt)

## Getting Help

For cluster-specific issues:
- Yale Bouchet documentation: Check Yale HPC documentation
- Submit ticket to Yale HPC support

For training/code issues:
- GitHub Issues: https://github.com/KellerJordan/modded-nanogpt/issues
- Original repo discussions

## Example Workflow

```bash
# First time setup
module load CUDA/12.6 Python/3.10
pip install --user -r requirements.txt
pip install --user --pre torch --index-url https://download.pytorch.org/whl/nightly/cu126 --upgrade
python data/cached_fineweb10B.py 9

# Submit job
./submit_bouchet.sh

# Monitor (in another terminal)
watch -n 5 squeue -u $USER
tail -f logs/train_<job_id>.out

# After completion, check results
grep "val_loss" logs/train_<job_id>.out
```

## Notes

- **First Run**: Expect ~7 minutes of compilation time (one-time only)
- **Subsequent Runs**: Should complete in ~5-6 minutes
- **Data**: ~9GB download for 900M tokens
- **Disk Space**: Ensure you have ~15GB free for data + checkpoints
- **Checkpointing**: Disabled by default. Enable in `train_gpt.py` if needed

---

**Questions or Issues?** Open an issue on GitHub or contact Yale HPC support for cluster-specific problems.
