import itertools
import os
import torch
from torch.utils.tensorboard import SummaryWriter
import argparse
import importlib
import pickle

# 你需要确保下面这些导入路径与你的项目结构一致
# from data_loader import build_loaders
# from evaluate import evaluate
# from train import train_one_config


def run_hyperparameter_search(prep, word_to_ix, model_class, vocab_size, tagset_size, collate_fn,
                              param_grid, epochs: int = 10, batch_size: int = 32,
                              device: torch.device | None = None, best_model_path: str = 'best_model.pt'):
    """Run a grid search over hyperparameters and save the best model on the VAL set."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build data loaders once
    train_loader, val_loader = build_loaders(prep, word_to_ix, batch_size=batch_size, collate_fn=collate_fn)

    param_sets = list(itertools.product(
        param_grid["embedding_dim"],
        param_grid["hidden_dim"],
        param_grid["dropout"],
        param_grid["lr"],
    ))

    best_val_loss = float('inf')
    best_params = None

    for emb_dim, hid_dim, dropout, lr in param_sets:
        print(f"Starting training: emb={emb_dim}, hid={hid_dim}, dropout={dropout}, lr={lr}")

        model = model_class(emb_dim, hid_dim, vocab_size, tagset_size, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        writer = SummaryWriter(f"runs/emb{emb_dim}_hid{hid_dim}_drop{dropout}_lr{lr}")

        loss_fn = __import__('torch').nn.CrossEntropyLoss(
            ignore_index=-1, reduction='none')

        # Simple per-config training loop (no early stopping for simplicity)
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

                per_token_loss = loss_fn(logits_flat, targets_flat)
                mask = targets_flat != -1
                loss = (per_token_loss * mask).sum() / mask.sum()

                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation loss
            val_loss = float('inf')
            try:
                from evaluate import evaluate
                val_loss = evaluate(model, val_loader, loss_fn, device, tagset_size)
            except Exception:
                pass

            writer.add_scalar("Loss/train", total_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            print(f"Epoch {epoch} | train {total_loss:.4f} | val {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_params = {
                    'embedding_dim': emb_dim,
                    'hidden_dim': hid_dim,
                    'dropout': dropout,
                    'lr': lr,
                }
                # Save checkpoint for best config
                torch.save({
                    'model_state_dict': model.state_dict(),
                    'embedding_dim': emb_dim,
                    'hidden_dim': hid_dim,
                    'dropout': dropout,
                    'lr': lr,
                }, best_model_path)
                print("New best model saved for current config.")

        writer.close()

    print("Hyperparameter search finished.")
    print("Best config:", best_params, "Val Loss:", best_val_loss)
    return best_params, best_val_loss


def _load_sentences(prep, part: str) -> list:
    if part == 'train':
        fpaths = getattr(prep, 'TRAIN_FILES', [])
    elif part in ('val', 'dev', 'val_set'):
        fpaths = getattr(prep, 'VAL_FILES', None)
        if not fpaths:
            dev = getattr(prep, 'DEV_FILE', None)
            fpaths = [dev] if dev is not None else []
    elif part == 'test':
        fpaths = getattr(prep, 'TEST_FILE', None)
        if isinstance(fpaths, str):
            fpaths = [fpaths]
        elif fpaths is None:
            fpaths = []
    else:
        raise ValueError(f"Unknown data part: {part}")

    sentences = []
    for p in fpaths:
        if p is None:
            continue
        sentences.extend(prep.load_file(p))
    return sentences


def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prep_module', default='utils', help='Python module containing preprocessing class')
    parser.add_argument('--word_to_ix_path', required=True, help='Path to pickled word_to_ix mapping')
    parser.add_argument('--model_class', default='model.ner:LSTMTagger', help='module_path:ClassName')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--log_dir', default='runs')
    parser.add_argument('--embedding_dims', default='64 128')
    parser.add_argument('--hidden_dims', default='64 128')
    parser.add_argument('--dropouts', default='0.3 0.5')
    parser.add_argument('--lrs', default='0.001 0.0005')
    parser.add_argument('--best_model_path', default='best_model.pt')
    parser.add_argument('--device', default='cpu')

    args = parser.parse_args()

    # Import prep and instantiate
    prep_mod = importlib.import_module(args.prep_module)
    prep = getattr(prep_mod, 'preprocessing')() if hasattr(prep_mod, 'preprocessing') else None
    if prep is None:
        raise SystemExit('prep_module must expose a preprocessing class named preprocessing')

    # Load word_to_ix
    with open(args.word_to_ix_path, 'rb') as f:
        word_to_ix = pickle.load(f)

    vocab_size = len(word_to_ix)

    # Compute tagset_size from train data
    train_sentences = _load_sentences(prep, 'train')
    tagset = sorted({t for s in train_sentences for t in s['tags']})
    tagset_size = len(tagset)

    # Import model class
    mod_name, attr = args.model_class.split(':')
    mod = importlib.import_module(mod_name)
    model_class = getattr(mod, attr)

    # Build param grids
    embedding_dims = list(map(int, args.embedding_dims.strip().split()))
    hidden_dims = list(map(int, args.hidden_dims.strip().split()))
    dropouts = list(map(float, args.dropouts.strip().split()))
    lrs = list(map(float, args.lrs.strip().split()))

    param_grid = {
        'embedding_dim': embedding_dims,
        'hidden_dim': hidden_dims,
        'dropout': dropouts,
        'lr': lrs,
    }

    best_params, best_val_loss = run_hyperparameter_search(
        prep, word_to_ix, model_class, vocab_size, tagset_size, collate_fn=None,
        param_grid=param_grid, epochs=args.epochs, batch_size=args.batch_size,
        device=torch.device(args.device) if args.device != 'cpu' else torch.device('cpu'),
        best_model_path=args.best_model_path
    )

    print("Best config:", best_params)
    print("Best val loss:", best_val_loss)


if __name__ == '__main__':
    main_cli()
