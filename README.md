# MiniGPT V1 – Language Model from Scratch

MiniGPT is a personal AI project in which I am developing and training my own small language model from scratch using Python and PyTorch.

The goal of this first version is to generate and complete short English stories. Given the beginning of a story, the trained model should be able to continue it independently by predicting what comes next.

**Example of the intended functionality:**

- **Input:** "Once upon a time, there was a little girl named Lily who found a mysterious box in her garden."
- **Output:** The model continues the story by generating new text based on the given input.

Rather than using an existing pre-trained AI model, I am implementing the underlying architecture, text processing pipeline and training system myself.

The project currently consists of approximately 5.3 million trainable parameters and is being trained on the TinyStories dataset using a consumer-grade GPU.

**Current status:** Version 1 — the architecture and training pipeline are fully implemented and initial training experiments have been successful. Text generation is the next development milestone.

## Key Features

- Custom byte-level Byte Pair Encoding (BPE) tokenizer
- Custom dataset and random sampling pipeline
- Learnable token and positional embeddings
- Causal self-attention
- Multi-head attention
- Feed-forward neural networks
- Residual connections and layer normalization
- GPU-accelerated training using CUDA
- Checkpoint saving and resumable training
- Live experiment tracking using Weights & Biases
- Training performance monitoring and estimated completion time

## Model Architecture

MiniGPT is a decoder-only Transformer trained using autoregressive next-token prediction.

| Hyperparameter         |         Value |
| ---------------------- | ------------: |
| Trainable Parameters   |     5,294,081 |
| Vocabulary Size        |         4,097 |
| Context Length         |           128 |
| Embedding Dimension    |           256 |
| Transformer Blocks     |             4 |
| Attention Heads        |             4 |
| Head Dimension         |            64 |
| Feed-Forward Dimension |         1,024 |
| Dropout                |           0.1 |
| Batch Size             |            32 |
| Optimizer              |         AdamW |
| Learning Rate          |          3e-4 |
| Loss Function          | Cross-Entropy |

### Architecture Overview

```text
Input Token IDs
       |
       v
Token + Positional Embeddings
       |
       v
+-----------------------------+
| Transformer Block (x4)      |
|                             |
| Layer Normalization         |
| Causal Multi-Head Attention |
| Residual Connection         |
| Layer Normalization         |
| Feed-Forward Network        |
| Residual Connection         |
+-----------------------------+
       |
       v
Final Layer Normalization
       |
       v
Linear Language Modeling Head
       |
       v
Next-Token Logits
```

## Tokenizer

The tokenizer implements byte-level BPE from scratch, including:

- UTF-8 byte encoding
- Token pair frequency analysis
- Iterative vocabulary construction
- Token merging
- Text encoding and decoding
- Tokenizer serialization and loading
- End-of-sequence token handling

The tokenizer uses a vocabulary of 4,096 tokens, extended by a dedicated end-of-sequence token for language model training.

## Dataset

The model is trained on the [TinyStories dataset](https://huggingface.co/datasets/roneneldan/TinyStories), which contains short English stories designed for training small language models.

The data pipeline processes approximately:

- 2.12 million training stories
- 22,000 validation stories

The tokenized datasets are stored locally as PyTorch tensors to avoid repeated preprocessing.

Training sequences are sampled from the tokenized dataset using randomly selected starting positions. Input and target sequences are shifted by one token to enable next-token prediction.

## Training Results

Initial training experiments were conducted on a consumer-grade NVIDIA GPU.

| Hardware     | Specification           |
| ------------ | ----------------------- |
| GPU          | NVIDIA GeForce RTX 3060 |
| VRAM         | 12 GB                   |
| RAM          | 32 GB                   |
| Framework    | PyTorch                 |
| Acceleration | CUDA                    |

### Initial Training Run

| Metric                    |               Result |
| ------------------------- | -------------------: |
| Training Steps            |                5,000 |
| Processed Token Positions |           20,480,000 |
| Training Loss             |               \~3.72 |
| Validation Loss           |               \~3.48 |
| Training Duration         |      Under 5 minutes |
| Throughput                | \~68,000+ tokens/sec |

Both training and validation loss decreased consistently during the initial training experiment, indicating successful optimization.

These results represent an early training checkpoint rather than a fully trained language model.

### Training Metrics

![Training Metrics](assets/training_metrics.png)

*Training loss and perplexity over 5,000 training steps.*

### Validation Metrics


![Validation Metrics](assets/validation_metrics.png)

*Validation loss and perplexity over 5,000 training steps.*

## Experiment Tracking

Weights & Biases is integrated into the custom training pipeline to monitor:

- Training and validation loss
- Perplexity
- Training steps per second
- Tokens processed per second
- Estimated remaining training time
- GPU utilization and temperature
- GPU memory consumption

The W&B run ID is stored alongside model and optimizer states, allowing experiments to be resumed across multiple training sessions.

## Checkpointing

The checkpoint system stores:

- Model parameters
- Optimizer state
- Global training step
- Weights & Biases run ID

Checkpoints are written to temporary files before replacing the previous checkpoint, reducing the risk of corrupted checkpoints during interrupted writes.

Training can be interrupted between sessions and resumed without losing previously saved model progress.

## Project Structure

```text
MiniGPT/
├── Tokenizer.py       # Custom byte-level BPE tokenizer
├── dataset.py         # Dataset and sequence sampling
├── model.py           # Transformer architecture
├── trainer.py         # Training and validation pipeline
├── main.py            # Data preparation and training
├── requirements.txt   # Python dependencies
├── .gitignore
└── README.md
```

Training datasets, model checkpoints and local experiment logs are excluded from version control.

## Getting Started

Clone the repository and install the required dependencies.

```bash
git clone <repository-url>
cd MiniGPT
python -m pip install -r requirements.txt
```

For GPU acceleration, install a CUDA-compatible version of PyTorch following the [official installation instructions](https://pytorch.org/get-started/locally/).

Download the TinyStories dataset and prepare the training and validation CSV files in the local `data/` directory.

Authenticate with Weights & Biases:

```bash
wandb login
```

Start training:

```bash
python main.py
```

## Development Roadmap

- [x] Custom BPE tokenizer
- [x] Dataset preprocessing and tokenization
- [x] Transformer architecture
- [x] Forward and backward pass testing
- [x] Causal masking verification
- [x] GPU-accelerated training
- [x] Checkpoint saving and loading
- [x] Resumable training
- [x] Weights & Biases integration
- [ ] Autoregressive text generation
- [ ] Temperature and top-k sampling
- [ ] Mixed precision training
- [ ] Optimized attention implementation
- [ ] Larger model configurations
- [ ] Inference API and interactive web interface

## Motivation

This project is part of my ongoing exploration of deep learning and artificial intelligence as a Data Science and AI student at Julius-Maximilians-Universität Würzburg.

Rather than treating language models as black boxes, I aim to understand their underlying mathematical principles, architectural decisions, training dynamics and computational requirements through hands-on implementation.

The project is under active development.

