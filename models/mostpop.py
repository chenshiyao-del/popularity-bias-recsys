"""Most popular: recommend the items with the most training interactions to every user."""
import torch


def build(u, i, cnt, n_users, n_items, dev, row_slicer):
    """Score every item by its popularity.

    Args:
        u, i: user and item index of every training interaction (unused here).
        cnt: number of training interactions per item; this is each item's score.
        n_users, n_items: number of users and items (unused here).
        dev: torch device ("cuda" or "cpu").
        row_slicer: helper from run.py for pulling sparse rows onto the GPU (unused here).

    Returns:
        score(a, b, rows): scores of every item for users a..b-1 (the same for every user).
    """
    pop = torch.tensor(cnt, dtype=torch.float32, device=dev)
    return lambda a, b, rows: pop.repeat(b - a, 1)
