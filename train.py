import torch
import evaluate


def train_one_config(model, optimizer, train_loader, val_loader, loss_fn, device, tagset_size, epochs: int,
                     best_model_path: str | None = None, verbose: bool = True, log_writer=None):
    """Train a single hyperparameter configuration. Returns best validation loss observed."""
    best_val_loss = float('inf')
    if log_writer is not None:
        log_writer.flush()

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for sentences, targets in train_loader:
            sentences = sentences.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            logits = model(sentences)
            logits_flat = logits.view(-1, tagset_size)
            targets_flat = targets.view(-1)

            # per-token loss (ignore padding with -1)
            per_token_loss = loss_fn(logits_flat, targets_flat)
            mask = targets_flat != -1
            loss = (per_token_loss * mask).sum() / mask.sum()

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Evaluate on validation set
        val_loss = evaluate(model, val_loader, loss_fn, device, tagset_size)

        if log_writer is not None:
            log_writer.add_scalar("Loss/train", total_loss, epoch)
            log_writer.add_scalar("Loss/val", val_loss, epoch)

        if verbose:
            print(
                f"Epoch {epoch} | train loss {total_loss:.4f} | val loss {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            if best_model_path:
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "embedding_dim": getattr(model, 'embedding_dim', None),
                    "hidden_dim": getattr(model, 'hidden_dim', None),
                    "dropout": getattr(model, 'dropout', None),
                    "lr": getattr(optimizer, 'param_groups', [{}])[0].get('lr', None)
                }, best_model_path)
                print("New best model saved.")

    return best_val_loss
