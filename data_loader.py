from typing import List

from torch.utils.data import DataLoader


def _load_sentences(prep, part: str) -> List[dict]:
    """Load sentences for a given data part.

    part can be 'train', 'val' (or 'dev', 'val_set'), or 'test'.
    VAL_FILES is preferred if available; otherwise DEV_FILE is used for validation.
    """
    if part == 'train':
        fpaths = getattr(prep, 'TRAIN_FILES', [])
    elif part in ('val', 'dev', 'val_set'):
        fpaths = getattr(prep, 'DEV_FILE', None)
        if not fpaths:
            # Fallback to development/validation file
            dev = getattr(prep, 'VAL_FILES', None)
            fpaths = [dev] if dev is not None else []
    elif part == 'test':
        fpaths = getattr(prep, 'TEST_FILE', None)
        if isinstance(fpaths, str):
            fpaths = [fpaths]
        elif fpaths is None:
            fpaths = []
    else:
        raise ValueError(f"Unknown data part: {part}")

    sentences: List[dict] = []
    for p in fpaths:
        if p is None:
            continue
        sentences.extend(prep.load_file(p))
    return sentences


def build_loaders(prep, word_to_ix, batch_size: int = 32, collate_fn=None):
    """Build training and validation DataLoaders from the provided prep object.

    collate_fn can be None to use the default from the dataset module.
    """
    train_sentences = _load_sentences(prep, 'train')
    val_sentences = _load_sentences(prep, 'val')

    train_data = [(item["tokens"], item["tags"]) for item in train_sentences]
    val_data = [(item["tokens"], item["tags"]) for item in val_sentences]

    from dataset import NERDataset  # assumes your dataset implementation
    train_dataset = NERDataset(train_data, word_to_ix)
    val_dataset = NERDataset(val_data, word_to_ix)

    # Resolve default collate_fn if not provided
    if collate_fn is None:
        try:
            from dataset import collate_fn as default_collate_fn
            collate_fn = default_collate_fn
        except Exception:
            collate_fn = None

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(
        val_dataset,   batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader
