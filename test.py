from model import MiniGPT
from torch import nn
import torch
from torch.utils.data import DataLoader
from dataset import TextDataset

model = MiniGPT()


#forward test

x = torch.randint(0, 4097, (2, 128))

logits = model(x)

print("Input shape:", x.shape)
print("Output shape:", logits.shape)

num_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print(f"Trainable parameters: {num_params:,}")


#backward test

x = torch.randint(0, 4097, (2, 128))
y = torch.randint(0, 4097, (2, 128))

criterion = nn.CrossEntropyLoss()

logits = model(x)

loss = criterion(
    logits.reshape(-1, 4097),
    y.reshape(-1)
)

print("Loss:", loss.item())

loss.backward()


#gradient test

for name, param in model.named_parameters():

    if param.requires_grad:
        if param.grad is None:
            print(f"No gradient: {name}")

        elif not torch.isfinite(param.grad).all():
            print(f"Invalid gradient: {name}")

        else:
            print(f"OK: {name}")


#causal mask test

model.eval()

x1 = torch.randint(0, 4097, (1, 128))
x2 = x1.clone()

x2[:, 64:] = torch.randint(0, 4097, (1, 64))

with torch.no_grad():
    logits1 = model(x1)
    logits2 = model(x2)

print("Causal Mask Test:", torch.allclose(
    logits1[:, :64, :],
    logits2[:, :64, :],
    atol=1e-5
))


#GPU test

print("CUDA available:", torch.cuda.is_available())
print("PyTorch version:", torch.__version__)
print("CUDA version:", torch.version.cuda)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

    props = torch.cuda.get_device_properties(0)

    print(f"VRAM: {props.total_memory / 1024**3:.2f} GB")