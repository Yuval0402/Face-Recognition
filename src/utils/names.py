from __future__ import annotations

import re


def clean_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_")
    if not cleaned:
        raise ValueError("Name must contain at least one letter or number.")
    return cleaned
