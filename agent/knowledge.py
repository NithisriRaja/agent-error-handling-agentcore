"""Policy search over the local policy files, with a backup wrapper for outages."""

import re
from pathlib import Path
from typing import Protocol

POLICY_DIR = Path(__file__).parent.parent / "knowledge"


class KnowledgeBaseError(Exception):
    """The knowledge base could not be searched."""


class KnowledgeBase(Protocol):
    def search(self, query: str) -> dict: ...


class LocalKnowledgeBase:
    """Keyword search over the policy files in knowledge/."""

    def __init__(self, folder: Path = POLICY_DIR):
        self.passages = [
            p.strip()
            for f in sorted(folder.glob("*.md"))
            for p in f.read_text(encoding="utf-8").split("\n\n")
            if p.strip() and not p.startswith("#")
        ]

    def search(self, query: str) -> dict:
        wanted = self._words(query)
        best = max(self.passages, key=lambda p: len(wanted & self._words(p)), default="")
        if not wanted & self._words(best):
            return {"text": "No policy found.", "source": "local copy"}
        return {"text": best, "source": "local copy"}

    @staticmethod
    def _words(text: str) -> set[str]:
        # Cut to five letters so "returned" matches "return", and skip short words.
        return {w[:5] for w in re.findall(r"[a-z]{4,}", text.lower())}


class WithBackup:
    """Search the backup when the primary is down. The result says which one answered."""

    def __init__(self, primary: KnowledgeBase, backup: KnowledgeBase):
        self.primary, self.backup = primary, backup

    def search(self, query: str) -> dict:
        try:
            return self.primary.search(query)
        except KnowledgeBaseError:
            return self.backup.search(query)

