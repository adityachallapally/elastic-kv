from __future__ import annotations
from typing import List, Tuple, Optional, Any


class PageInfo:
    """Metadata about a KV page. Minimal in v0.1."""
    __slots__ = ("page_id", "first_token_pos", "num_tokens")

    def __init__(self, page_id: int, first_token_pos: int, num_tokens: int) -> None:
        self.page_id = page_id
        self.first_token_pos = first_token_pos
        self.num_tokens = num_tokens


class Policy:
    """Base interface for any eviction or retention policy."""

    name: str = "base"

    def decide(
        self,
        pages: List[PageInfo],
        stats: Optional[Any],
        budget_pages: Optional[int],
    ) -> Tuple[List[int], List[int]]:
        """
        Return two lists:
        keep_ids: page ids to keep in device memory
        evict_ids: page ids to evict or move
        v0.1 returns all keep, none evict
        """
        raise NotImplementedError


class NoOpPolicy(Policy):
    """No change policy: never evict, never move pages."""

    name: str = "noop"

    def decide(
        self,
        pages: List[PageInfo],
        stats: Optional[Any],
        budget_pages: Optional[int],
    ) -> Tuple[List[int], List[int]]:
        keep = [p.page_id for p in pages]
        evict: List[int] = []
        return keep, evict


def make_policy(name: str) -> Policy:
    name = name.lower()
    if name in ("noop", "no_op", "none"):
        return NoOpPolicy()
    raise ValueError(f"Unknown policy: {name}")
