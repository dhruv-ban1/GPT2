# GPT-2 From Scratch

A small educational implementation of a GPT-style autoregressive language model in PyTorch. The project includes a transformer architecture, a tokenized text dataset, experimental training scripts, and a Jupyter notebook. It is intended for learning and experimentation; it does not load pretrained GPT-2 weights.

## Features

- GPT-style decoder blocks with causal self-attention, residual connections, layer normalization, and an MLP.
- GPT-2 byte-pair encoding through `tiktoken`.
- Sliding-window input/label pairs for next-token training.
- Example training scripts for a basic setup, a faster mixed-precision setup, and distributed data parallel training.
- A downloader for the Tiny Shakespeare training text.

## Project layout

| Path | Purpose |
| --- | --- |
| `gpt2_arch.py` | Basic GPT-style model and training experiment. |
| `gpt2_fast.py` | Training experiment with mixed precision and a learning-rate schedule. |
| `gpt2_DDP.py` | Multi-GPU DistributedDataParallel training experiment. |
| `dataset.py` | Sliding-window PyTorch dataset that produces input and next-token label tensors. |
| `download_dataset.py` | Downloads Tiny Shakespeare to `data/tinyshakespeare/input.txt`. |
| `training.ipynb` | Notebook with the project’s model and training experiments. |
| `requirements.txt` | Python package dependencies. |

The downloaded dataset is deliberately not tracked by Git. Run the downloader after cloning to create it locally.

## Requirements

- Python 3.10 or newer
- PyTorch 2.0 or newer
- A CPU, Apple Silicon, or CUDA-capable NVIDIA GPU, depending on the training script and desired speed

The model can run on CPU, but training is computationally expensive. The distributed training script specifically requires CUDA and NVIDIA's NCCL backend; run it in a compatible Linux environment with multiple GPUs.

## Setup

From the project directory, create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

On macOS or Linux, activate the environment with:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

For NVIDIA GPUs, install the PyTorch build that matches your CUDA setup by following the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Install the other packages from `requirements.txt` into the same environment.

Download the training text:

```bash
python download_dataset.py
```

The script creates `data/tinyshakespeare/input.txt`. Internet access is required for this step. The training scripts expect that file to exist relative to the current working directory, so run them from the project root.

## Running the experiments

Run one of the single-process training experiments:

```bash
python gpt2_arch.py
```

or:

```bash
python gpt2_fast.py
```

The scripts select an available device where supported and print training metrics. Their model sizes, batch sizes, and training loops are currently configured in the source; adjust them to suit your hardware. The faster and distributed variants use mixed precision, so check device support if you encounter an autocast error.

For multi-GPU training, use a CUDA-enabled Linux environment and launch with `torchrun`, for example:

```bash
torchrun --standalone --nproc_per_node=2 gpt2_DDP.py
```

The distributed script has a large configured effective batch size and gradient-accumulation setting. Adjust those values and the number of training steps to match the dataset and available GPUs; its current settings are experimental and may need tuning for a particular setup.

To explore the notebook, open `training.ipynb` in Jupyter or VS Code after installing the dependencies and downloading the data. Select the virtual environment created above as the notebook kernel.

## Dataset and model notes

`GPT2Dataset` encodes each non-empty text item, inserts the tokenizer's end-of-text token between items, and creates overlapping windows. For each window, `GPT_input` contains the tokens and `label` contains the same sequence shifted by one position, forming a next-token prediction task.

The model code uses the GPT-2 tokenizer vocabulary and GPT-like transformer components. The scripts use small, fixed training experiments on the Tiny Shakespeare text; they are not full-scale GPT-2 training recipes. The scripts currently do not save checkpoints or provide a finished command-line generation interface.

## Troubleshooting

- **Missing dataset file:** Run `python download_dataset.py` from the repository root.
- **PyTorch/CUDA installation problems:** Install the PyTorch package matching your operating system and CUDA version using the official selector linked above.
- **Out-of-memory errors or slow training:** Use a smaller batch size, sequence length, or model configuration in the relevant script, or run on a suitable GPU.
- **Distributed training errors:** Confirm that CUDA, NCCL, and `torchrun` are available and that the launch uses one process per GPU. Distributed training is not supported by this script on CPU or Apple Silicon.

## License

No license is currently specified. Unless a license is added, reuse and redistribution of this project are not granted by default. The Tiny Shakespeare text is fetched from the separate source linked in `download_dataset.py` and is not included in this repository.
