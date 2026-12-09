"""Module for SQLite-backed cache manager with thread safety."""

import os
import threading
from pathlib import Path
from typing import Any

import dotenv
from sqlitedict import SqliteDict

dotenv.load_dotenv()


class CacheManager:
    """SQLite-backed cache manager with thread safety.

    Reads fall back to an older cache file for keys missing from the current one; writes only go to the current one.
    """

    def __init__(self, db_path: Path, lock: threading.Lock, model_name: str = "", fallback_path: Path | None = None):
        """Initialize CacheManager with database path, threading lock and an optional fallback database."""
        self.lock = lock
        self.db = SqliteDict(
            filename=str(db_path),
            autocommit=True,
        )
        self.fallback = (
            SqliteDict(filename=str(fallback_path), autocommit=True)
            if fallback_path is not None and fallback_path.exists()
            else None
        )
        # set model_name only if running locally by checking LOCAL env variable
        if os.getenv("LOCAL", "false") == "true":
            self.model_name = model_name
        else:
            self.model_name = ""

    def get(self, key: str) -> Any | None:
        """Retrieve any picklable value by key, from the fallback if the current cache has none."""
        with self.lock:
            value = self.db.get(f"{key}{self.model_name}", None)
            if value is None and self.fallback is not None:
                value = self.fallback.get(f"{key}{self.model_name}", None)
            return value

    def set(self, key: str, val: Any) -> None:
        """Store any picklable value under the given key."""
        with self.lock:
            self.db[f"{key}{self.model_name}"] = val

    def clear(self) -> None:
        """Clear all entries from the cache and its fallback."""
        with self.lock:
            self.db.clear()
            if self.fallback is not None:
                self.fallback.clear()
