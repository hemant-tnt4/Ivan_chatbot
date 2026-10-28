import os
import hashlib
from typing import List
from app.core.exceptions import AIEngineException
from app.core.logging import logger
from ingestion.schemas import IngestionFileSpec, KnowledgeSourceType, ScopeType


# Approved canonical 12-file scope classification matrix
KB_CLASSIFICATION_MAP = {
    "Global Guardrails & Evidence Rules.md": {
        "knowledge_base": "Global Rules",
        "source_type": KnowledgeSourceType.GLOBAL_RULES,
        "scope_type": ScopeType.GLOBAL,
        "persona_id": None
    },
    "Nav Behaviour & Voice.md": {
        "knowledge_base": "Nav Persona",
        "source_type": KnowledgeSourceType.BEHAVIOR,
        "scope_type": ScopeType.PERSONA,
        "persona_id": "nav"
    },
    "Decision Engine.md": {
        "knowledge_base": "Nav Persona",
        "source_type": KnowledgeSourceType.REASONING,
        "scope_type": ScopeType.PERSONA,
        "persona_id": "nav"
    },
    "Nav Thethi Profile.md": {
        "knowledge_base": "Nav Persona",
        "source_type": KnowledgeSourceType.FACTUAL,
        "scope_type": ScopeType.PERSONA,
        "persona_id": "nav"
    },
    "Inspirational inner circle.md": {
        "knowledge_base": "Nav Persona",
        "source_type": KnowledgeSourceType.SPECIAL_CONTEXT,
        "scope_type": ScopeType.PERSONA,
        "persona_id": "nav"
    },
    "SMAF 5x5 With Piller.md": {
        "knowledge_base": "SMAF Framework",
        "source_type": KnowledgeSourceType.FRAMEWORK,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "Strategic_Maturity_Assessment_KB1.md": {
        "knowledge_base": "SMAF Framework",
        "source_type": KnowledgeSourceType.FRAMEWORK,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "Maturity Code & AI Strategy Governance.md": {
        "knowledge_base": "Governance Framework",
        "source_type": KnowledgeSourceType.FRAMEWORK,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "TNT4 Company.md": {
        "knowledge_base": "Company",
        "source_type": KnowledgeSourceType.FACTUAL,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "Digital Transformation.md": {
        "knowledge_base": "Digital Transformation",
        "source_type": KnowledgeSourceType.FACTUAL,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "Media Content.md": {
        "knowledge_base": "Media",
        "source_type": KnowledgeSourceType.PUBLISHED_CONTENT,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "Podcasts.md": {
        "knowledge_base": "Podcasts",
        "source_type": KnowledgeSourceType.PUBLISHED_CONTENT,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    },
    "Website.md": {
        "knowledge_base": "Website Export",
        "source_type": KnowledgeSourceType.PUBLISHED_CONTENT,
        "scope_type": ScopeType.SHARED,
        "persona_id": None
    }
}


def calculate_sha256(file_path: str) -> str:
    """Computes SHA-256 hash of a canonical knowledge base file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(65536), b""):
            sha256_hash.update(byte_block)
    return sha256_hash.hexdigest()


class KBLoader:
    """Scans and reads canonical Markdown knowledge base files."""

    def __init__(self, kb_dir: str = "knowledge_base"):
        self.kb_dir = kb_dir

    def scan_files(self) -> List[IngestionFileSpec]:
        """Scans kb_dir and returns file specifications for all valid Markdown files."""
        if not os.path.exists(self.kb_dir):
            logger.error(f"Knowledge base directory '{self.kb_dir}' not found.")
            raise AIEngineException(f"Knowledge base directory '{self.kb_dir}' not found.")

        specs = []
        for file_name in sorted(os.listdir(self.kb_dir)):
            if not file_name.endswith(".md"):
                continue

            file_path = os.path.join(self.kb_dir, file_name)
            checksum = calculate_sha256(file_path)

            # Match against classification matrix or fallback
            default_source_type = (
                KnowledgeSourceType.PUBLISHED_CONTENT
                if any(k in file_name.lower() for k in ("scraped", "website", "crawl"))
                else KnowledgeSourceType.FACTUAL
            )
            meta = KB_CLASSIFICATION_MAP.get(file_name, {
                "knowledge_base": file_name.replace(".md", ""),
                "source_type": default_source_type,
                "scope_type": ScopeType.SHARED,
                "persona_id": None
            })

            spec = IngestionFileSpec(
                file_path=file_path,
                file_name=file_name,
                knowledge_base=meta["knowledge_base"],
                source_type=meta["source_type"],
                scope_type=meta["scope_type"],
                persona_id=meta["persona_id"],
                checksum=checksum
            )
            specs.append(spec)

        logger.info(f"Scanned {len(specs)} canonical knowledge base files in '{self.kb_dir}'.")
        return specs

    def read_file_content(self, file_path: str) -> str:
        """Reads raw canonical Markdown file without altering content."""
        with open(file_path, "r", encoding="utf-8") as f:
            return f.read()
