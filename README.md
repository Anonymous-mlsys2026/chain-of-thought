
# Overview

This project contains training scripts, task generators, and data modules for experimenting with algorithmic and symbolic reasoning tasks  and training one-layer transformer model.

## Learning algorithms

### Usage
Prerequisites
- Python 3.8+ (see `environment.yml` / `requirements.txt` for specifics)

Install dependencies (example):

```bash
cd learning-algorithms
pip install -r requirements.txt
# or create the conda env: conda env create -f environment.yml
```

Several convenience shell scripts are available under `scripts/` for common training setups and grouped experiments:

```bash
# Test noise stability
bash scripts/noise_stability.sh 

# Implement our reweight method
bash scripts/reweight.sh
```

Please check the input and output length of each tasks before training:

```bash
python test_data_length.py
```


### Repository layout

- `train.py`, `train_clrs_text.py`, `train_math.py` — top-level Python entrypoints that wire datasets, models, and training loops.
- `clrs_text_tasks/` — CLRS-style text task definitions, encoders, and utilities. Key files:
	- `tasks.py`, `graph_text_encoder.py`, `utils.py`, `name_dictionaries.py`
- `graph_tasks/` — graph task generators and utilities. Contains scriptable generators and helpers used to produce training instances.
- `scripts/` — bash helpers to run grouped experiments, training batches, and evaluation runs. See subfolders for specialized experiments (CLRS-text, LEGO).
- `src/` — core PyTorch/Lightning datamodules and model wiring used by training scripts. Notable files and folders:
	- `src/custom/` — data modules and task-specific data loaders.
	- `src/model/` — model wrappers and architecture definitions.
- `model/` — model definitions and architectures used in experiments.
- `utils/` — assorted utility code used across scripts and training.


## Training a Linear Self-Attention Model for Weight Prediction
    
Training a one-layer linear self-attention model for predicting weights of linear functions from in-context examples.


### Experimental Setup

The task is to learn to predict the weights `w*` of a linear function from example input-output pairs:
- Given examples: `(x_1, y_1), ..., (x_n, y_n)` where `y_i = w* · x_i`
- Goal: Predict `w*`

#### Model Architecture

- **Input**: Sequence of `(x, y)` pairs concatenated
- **Embedding**: Linear projection to `d_model` dimensions
- **Linear Attention**: One layer without softmax normalization
  - `Attention(Q, K, V) = Q(K^T V)`
- **Output**: Linear projection to predict weight vector

### Usage

Basic Training:

```bash
python train.py --input_dim 20 --n_examples 50 --epochs 100
```

With Custom Parameters:

```bash
python train.py \
  --input_dim 20 \
  --n_examples 50 \
  --d_model 128 \
  --d_key 64 \
  --d_value 64 \
  --batch_size 64 \
  --epochs 100 \
  --lr 1e-3 \
  --use_scheduler \
  --save_dir checkpoints
```

With Wandb Logging:

```bash
python train.py \
  --use_wandb \
  --wandb_project linear-attention-weight-prediction \
  --wandb_run_name experiment-1
```

### Key Parameters

- `--input_dim`: Dimension of the weight vector (default: 20)
- `--n_examples`: Number of in-context examples per task (default: 50)
- `--n_train_tasks`: Number of training tasks (default: 10000)
- `--d_model`: Model embedding dimension (default: 128)
- `--d_key`, `--d_value`: Attention key/value dimensions (default: 64)
- `--batch_size`: Batch size (default: 64)
- `--epochs`: Number of epochs (default: 100)
- `--lr`: Learning rate (default: 1e-3)
- `--noise_std`: Standard deviation of output noise (default: 0.0)

### Results

The model is evaluated using mean squared error (MSE) between predicted and true weights.
Best model is saved based on validation loss.
