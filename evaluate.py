import torch


def evaluate(model, dataloader, loss_fn, device, tagset_size: int):
    """Validate model on dataloader. Returns average loss per token (ignoring padding)."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    with torch.no_grad():
        for sentences, targets in dataloader:
            sentences = sentences.to(device)
            targets = targets.to(device)

            logits = model(sentences)  # [B, T, TAGSET_SIZE]
            logits_flat = logits.view(-1, tagset_size)
            targets_flat = targets.view(-1)

            per_token_loss = loss_fn(logits_flat, targets_flat)  # reduction='none'
            mask = targets_flat != -1
            total_loss += (per_token_loss * mask).sum().item()
            total_tokens += mask.sum().item()

    return total_loss / total_tokens if total_tokens > 0 else float('inf')
