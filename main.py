from tokenizer import Tokenizer
import pandas as pd
import os
from dataset import TextDataset
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm
import torch
from model import MiniGPT
from torch import nn
from train import Trainer

#Data prep

train_df = pd.read_csv("data/train.csv")
val_df = pd.read_csv("data/validation.csv")

train_stories = train_df["text"].dropna().tolist()
val_stories = val_df["text"].dropna().tolist()

print("CSV files loaded.", flush=True)


VOCAB_SIZE = 4096
TOKENIZER_TRAIN_STORIES = 5000

tokenizer = Tokenizer()
path = "tokenizer.pk1"

if os.path.exists(path):
    tokenizer.load(path)
    print("Tokenizer loaded.")
else:
    training_text = "\n\n".join(
    train_stories[:TOKENIZER_TRAIN_STORIES]
    )

    tokenizer.train(training_text, VOCAB_SIZE)
    tokenizer.save(path)

    print("Tokenizer trained and saved.")

print("starting encoding...", flush=True)

EOS_TOKEN = len(tokenizer.vocab)

if os.path.exists("data/train_tokens.pt"):
    training_tokens = torch.load(
        "data/train_tokens.pt",
        weights_only = True
    )
    print("training_tokens loaded")
else:
    training_tokens = []
    for story in tqdm(train_stories, desc="Encoding training data"):
        training_tokens.extend(tokenizer.encode(story))
        training_tokens.append(EOS_TOKEN)

    training_tokens = torch.tensor(
        training_tokens, dtype=torch.long
    )
    torch.save(
        torch.tensor(training_tokens, dtype=torch.long),
        "data/train_tokens.pt"
    )
    print("training_tokens saved")
    
if os.path.exists("data/val_tokens.pt"):
    validation_tokens = torch.load(
        "data/val_tokens.pt",
        weights_only = True
    )
    print("validation_tokens loaded")
else:
    validation_tokens = []
    for story in tqdm(val_stories, desc="Encoding validation data"):
        validation_tokens.extend(tokenizer.encode(story))
        validation_tokens.append(EOS_TOKEN)

    validation_tokens = torch.tensor(
        validation_tokens, dtype=torch.long
    )

    torch.save(
        torch.tensor(validation_tokens, dtype=torch.long),
        "data/val_tokens.pt"
    )
    print("validation_tokens saved")

print("encoding finished")

train_dataset = TextDataset(training_tokens, 128)
val_dataset = TextDataset(validation_tokens, 128)

train_sampler = RandomSampler(
    train_dataset,
    replacement=True,
    num_samples=100_000
)
train_dataloader = DataLoader(
    train_dataset,
    batch_size=32,
    sampler=train_sampler,
    pin_memory=True
)

val_dataloader = DataLoader(
    val_dataset,
    batch_size=32,
    shuffle=False
)

from model import MiniGPT
from train import Trainer
import torch
import torch.nn as nn

# Device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# Model
model = MiniGPT(
    vocab_size=4097,
    embedding_dim=256,
    num_heads=4,
    context_length=128,
    num_layers=4
).to(device)

print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters()
        if p.requires_grad)
)

# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4
)

# Loss Function
criterion = nn.CrossEntropyLoss()

# Trainer
trainer = Trainer(
    model=model,
    train_loader=train_dataloader,
    val_loader=val_dataloader,
    optimizer=optimizer,
    criterion=criterion,
    device=device
)

# Training
losses, val_losses = trainer.train(
    max_steps=5000,
    log_intervall=10,
    val_intervall=100,
    checkpoint_intervall=100,
    checkpoint_path="checkpoints/wandb_test.pt",
    resume=True
)

print("Training finished.")





