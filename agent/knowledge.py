"""Policy search: a Bedrock Knowledge Base, with a local copy as the backup."""

import os
import re
from pathlib import Path
from typing import Protocol

POLICY_DIR = Path(__file__).parent.parent / "knowledge"


class KnowledgeBaseError(Exception):
    """The knowledge base could not be searched."""


class KnowledgeBase(Protocol):
    def search(self, query: str) -> dict: ...


class BedrockKnowledgeBase:
    """Amazon Bedrock Knowledge Bases, Retrieve API."""

    def __init__(self, knowledge_base_id: str, client=None):
        self.knowledge_base_id = knowledge_base_id
        if client is None:
            import boto3

            client = boto3.client("bedrock-agent-runtime")
        self.client = client

    def search(self, query: str) -> dict:
        from botocore.exceptions import BotoCoreError, ClientError

        try:
            response = self.client.retrieve(
                knowledgeBaseId=self.knowledge_base_id, retrievalQuery={"text": query}
            )
        except (BotoCoreError, ClientError) as e:
            raise KnowledgeBaseError(f"Bedrock Knowledge Base failed ({type(e).__name__})") from e
        texts = [r["content"]["text"] for r in response["retrievalResults"] if r["content"].get("text")]
        if not texts:
            return {"text": "No policy found.", "source": "bedrock"}
        return {"text": "\n\n".join(texts[:3]), "source": "bedrock"}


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


def knowledge_base_from_env() -> KnowledgeBase:
    local = LocalKnowledgeBase()
    knowledge_base_id = os.getenv("KNOWLEDGE_BASE_ID")
    return WithBackup(BedrockKnowledgeBase(knowledge_base_id), local) if knowledge_base_id else local
