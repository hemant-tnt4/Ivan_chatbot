"""Prompt loader for canonical Ivan response generation prompt."""

import os
from pathlib import Path
from typing import Optional

from app.core.logging import logger


class PromptLoader:
    """
    Loads the canonical Ivan prompt from the external file.

    The canonical prompt is the single source of truth for Ivan's behavior.
    It must be loaded from disk and not hardcoded.
    """

    def __init__(self, prompt_file_path: Optional[str] = None):
        """
        Initialize the prompt loader.

        Args:
            prompt_file_path: Optional custom path to the prompt file.
                             If not provided, uses the default relative path.
        """
        if prompt_file_path:
            self.prompt_file_path = Path(prompt_file_path)
        else:
            # Default path: project_root/prompt/ivan_response_generation.txt
            project_root = Path(__file__).parent.parent.parent
            self.prompt_file_path = project_root / "prompt" / "ivan_response_generation.txt"

        self._cached_prompt: Optional[str] = None

    def load(self) -> str:
        """
        Load the canonical Ivan prompt from the file.

        Returns:
            The complete prompt content as a string.

        Raises:
            FileNotFoundError: If the prompt file does not exist.
            IOError: If the file cannot be read.
        """
        if self._cached_prompt is not None:
            return self._cached_prompt

        if not self.prompt_file_path.exists():
            error_msg = f"Canonical Ivan prompt file not found: {self.prompt_file_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        try:
            with open(self.prompt_file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            if not content:
                error_msg = f"Canonical Ivan prompt file is empty: {self.prompt_file_path}"
                logger.error(error_msg)
                raise ValueError(error_msg)

            self._cached_prompt = content
            logger.info(f"Loaded canonical Ivan prompt from {self.prompt_file_path} ({len(content)} characters)")

            return content

        except IOError as e:
            error_msg = f"Failed to read canonical Ivan prompt file: {self.prompt_file_path}: {e}"
            logger.error(error_msg)
            raise IOError(error_msg) from e

    def reload(self) -> str:
        """
        Force reload the prompt from disk, clearing any cache.

        Returns:
            The freshly loaded prompt content.
        """
        self._cached_prompt = None
        return self.load()
