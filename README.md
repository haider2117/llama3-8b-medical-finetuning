# LLaMA-3-8B Medical Fine-Tuning 
This repository contains work attempting to fine-tune a LLaMA-3-8B Instruct model on medical Q&A data. The notebooks, processed data, and metrics produced by the runs are included in this workspace.

**Experiments Run:**
- **Test 1 — 2000 samples, 3 epochs:**  Short dataset (2K samples) trained for 3 epochs to evaluate multi-epoch behaviour on a small subset.
- **Test 2 — 5000 samples, 1 epoch:**  Larger short dataset (5K samples) run for a single epoch to measure single-pass performance and speed.
- **Test 3 — 4000 samples, 1 epoch:**  Mid-size short dataset (4K samples) run for a single epoch as another single-pass comparison.

These experiments are implemented in the notebooks under the `notebook/` folder. See the files named like `llama3_medical_finetuning_3epocs.ipynb` and `llama3_medical_finetuning_(1_epoc_4000Samples).ipynb` for full configuration and code.

**Model Used**
- Base model: `unsloth/llama-3-8b-Instruct-bnb-4bit` (a 4-bit quantized LLaMA-3 Instruct variant used via the Unsloth FastLanguageModel helper in the notebooks).
- Fine-tuning method: PEFT with LoRA adapters (rank `r=64` in the notebook), applied on projection layers. Training used QLoRA-style 4-bit base weights and LoRA adapters for parameter-efficient fine-tuning.

**Brief Architecture (high-level)**
- Model family: Decoder-only Transformer (LLaMA-3 family).
- Size: ~8 billion parameters (the underlying pre-trained model has ~8B parameters; LoRA adapters add a small number of trainable parameters only).
- Core components: stacked transformer decoder blocks composed of multi-head self-attention, feed-forward (MLP) layers, normalization layers, and positional encoding mechanisms. The model operates autoregressively (predicts next tokens given previous context).

Notes: the notebooks use a 4-bit quantized base checkpoint for memory efficiency and LoRA/PEFT to avoid updating the full model weights.

**Key Training Config (as used in notebooks)**
- `max_seq_length`: 4096
- `per_device_train_batch_size`: 2
- `gradient_accumulation_steps`: 8 (effective batch size = 2 * 8 = 16)
- `num_train_epochs`: varies per experiment (1 or 3)
- `learning_rate`: 2e-4
- `LoRA rank (r)`: 64
- Quantization: 4-bit (QLoRA style)

**Data & Outputs (paths in this workspace)**
- Processed data: `processed_data/llama3_medical_short/` and `processed_data/llama3_medical_short.csv`
- Notebooks: `notebook/` (contains the training notebooks and preprocessing code)
- Metrics and artifacts: `metrics/training_loss.csv`, `metrics/trainer_stats.json`, and saved images/plots may also be in `metrics/`

**How to push this project to GitHub (PowerShell commands)**
1. Initialize local repo, add files, create an initial commit:

```powershell
cd 'c:\Users\Haider\Desktop\reg\llama-3-8b_medical_finetuning'
git init
git add .
git commit -m "Initial commit: add fine-tuning notebooks, processed data refs, and metrics"
```

2. Create a remote repository on GitHub (via web or `gh` CLI) and add remote (example):

```powershell
# replace <your-github-username> and <repo-name> accordingly
git remote add origin https://github.com/<your-github-username>/<repo-name>.git
git branch -M main
git push -u origin main
```

Helpful notes before pushing:
- Large files (datasets, checkpoints) should not be pushed to GitHub. Add a `.gitignore` and keep checkpoints and raw datasets out of the repository. Example entries: `processed_data/*/train/`, `metrics/`, `model_outputs/`, `*.ckpt`, `*.pt`.
- Use Git LFS for large model files if you must store any weights in the repo.

**Files of interest**
- Notebook(s): `notebook/llama3_medical_finetuning_3epocs.ipynb`, `notebook/llama3_medical_finetuning_(1_epoc_4000Samples).ipynb`, etc.
- Processed dataset: `processed_data/llama3_medical_short/` and `processed_data/llama3_medical_short.csv`
- Metrics: `metrics/training_loss.csv`, `metrics/trainer_stats.json`

**Results (Loss Curves)**

The following loss-curve images summarize the training runs. Place the PNG files in `metrics/` (or update the paths below) so they render in the README.

- Test 1 — 2000 samples, 3 epochs

	![Test 1 loss curve](metrics/test1.png)

	Summary:
	- Initial Loss: 2.9075
	- Final Loss: 0.2158
	- Min Loss: 0.1944
	- Mean Loss: 0.9380
	- Total Steps: 375

- Test 2 — 5000 samples, 1 epoch

	![Test 2 loss curve](metrics/test2.png)

	Summary:
	- Initial Loss: 2.9204
	- Final Loss: 1.1546
	- Min Loss: 0.9800
	- Mean Loss: 1.5166
	- Total Steps: 250

- Test 3 — 4000 samples, 1 epoch

	![Test 3 loss curve](metrics/test3.png)

	Summary:
	- Initial Loss: 2.5591
	- Final Loss: 1.2304
	- Min Loss: 0.8592
	- Mean Loss: 1.4668
	- Total Steps: 313


