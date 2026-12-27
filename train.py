import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader 
from pathlib import Path
import wandb
import time

class Trainer:

    def __init__(self, model, train_loader: DataLoader, val_loader: DataLoader, optimizer, criterion, device):

        self.device = device
        self.model = model.to(device)

        self.train_loader = train_loader
        self.val_loader = val_loader

        self.criterion = criterion
        self.optimizer = optimizer

        self.global_step = 0

        self.wandb_id = None


    def train_step(self, x, y):

        self.model.train()

        x = x.to(self.device)
        y = y.to(self.device)

        self.optimizer.zero_grad()

        logits = self.model(x)

        logits = logits.reshape(-1, logits.size(-1))
        y = y.reshape(-1)

        loss = self.criterion(logits, y)
        loss.backward()

        self.optimizer.step()

        self.global_step += 1

        return loss.item()


    def train(self, max_steps, log_intervall=100, val_intervall=500, checkpoint_intervall=1000, 
              checkpoint_path="checkpoints/latest.pt", resume=True):

        if resume:
            if Path(checkpoint_path).is_file():
                self.loadCheckpoint(checkpoint_path)
                print("Resuming training at last checkpoint")
            else:
                print("No checkpoint found. Starting new training")
        else:
            print("Starting new training")

        wandb.init(
            entity="keller-keller-analytics",
            project="MiniGPT",
            name="MiniGPT-V1",
            id=self.wandb_id if resume else None,
            resume="allow" if resume else None,
            config={
                "vocab_size": 4097,
                "embedding_dim": 256,
                "num_heads": 4,
                "num_layers": 4,
                "context_length": 128,
                "batch_size": 32,
                "learning_rate": 3e-4,
                "max_steps": max_steps,
                "parameters": sum(
                    p.numel() for p in self.model.parameters()
                    if p.requires_grad
                )
            }
        
        )
        self.wandb_id = wandb.run.id

        data_iterator = iter(self.train_loader)
        losses = []
        val_losses = []
        batch_losses = []

        start_time = time.perf_counter()
        start_step = self.global_step

        while self.global_step < max_steps:

            try:
                x, y = next(data_iterator)

            except StopIteration:
                data_iterator = iter(self.train_loader)
                x, y = next(data_iterator)

            loss = self.train_step(x, y)
            metrics = {}
            batch_losses.append(loss)

            if self.global_step % log_intervall == 0:
                avg_loss = sum(batch_losses) / len(batch_losses)
                losses.append((self.global_step, avg_loss))

                elapsed = time.perf_counter() - start_time
                completed_steps = self.global_step - start_step

                steps_per_second = completed_steps / elapsed

                tokens_per_second = (
                    steps_per_second * x.numel()
                )

                remaining_seconds = (
                    max_steps - self.global_step
                ) / steps_per_second

                metrics.update({
                    "train/loss": avg_loss,
                    "train/perplexity": math.exp(avg_loss),
                    "performance/steps_per_second": steps_per_second,
                    "performance/tokens_per_second": tokens_per_second,
                    "performance/remaining_minutes": remaining_seconds / 60,
                    "performance/elapsed_minutes": elapsed / 60
                })

                print(
                    f"Step {self.global_step}/{max_steps} "
                    f"| Train Loss: {avg_loss:.4f} "
                    f"| Tokens/s: {tokens_per_second:.0f} "
                    f"| ETA: {remaining_seconds / 60:.1f} min",
                    flush=True
                )
                
                batch_losses = []


            if self.global_step % val_intervall == 0:
                val_loss = self.validate()
                val_losses.append((self.global_step, val_loss))

                metrics.update({
                    "val/loss": val_loss,
                    "val/perplexity": math.exp(val_loss)
                })

                print(
                    f"Step {self.global_step} "
                    f"| Val Loss: {val_loss:.4f}",
                    flush=True
                )

            if metrics:
                wandb.log(metrics, step=self.global_step)

            if self.global_step % checkpoint_intervall == 0:
                self.saveCheckpoint(checkpoint_path)


        if batch_losses:
            losses.append((self.global_step, sum(batch_losses) / len(batch_losses)))

        self.saveCheckpoint(checkpoint_path)

        wandb.finish()

        return losses, val_losses


    def validation_step(self, x, y):

        self.model.eval()

        x = x.to(self.device)
        y = y.to(self.device)

        with torch.no_grad():

            logits = self.model(x)

            logits = logits.reshape(-1, logits.size(-1))
            y = y.reshape(-1)

            loss = self.criterion(logits, y)

        return loss.item()

    def validate(self, max_batches=100):

        losses = []

        for i, (x, y) in enumerate(self.val_loader):

            if i == max_batches:
                break

            losses.append(self.validation_step(x, y))         

        return sum(losses) / len(losses)


    def saveCheckpoint(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)

        import os

        saved_model = self.model.state_dict()
        saved_optimizer = self.optimizer.state_dict()
        saved_step = self.global_step

        saved_dict = {
            "model": saved_model,
            "optimizer": saved_optimizer,
            "step": saved_step,
            "wandb_id": self.wandb_id
        }

        torch.save(saved_dict, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)

        print(f"Checkpoint saved at step {self.global_step}")


    def loadCheckpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)

        self.model.load_state_dict(checkpoint["model"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.global_step = checkpoint["step"]

        self.wandb_id = checkpoint.get("wandb_id")

        print(f"Checkpoint loaded at step {self.global_step}")







