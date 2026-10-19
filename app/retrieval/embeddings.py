from abc import ABC, abstractmethod
from typing import List
import httpx
from pydantic import SecretStr

from app.core.config import settings
from app.core.exceptions import RetrievalException
from app.core.logging import logger


class BaseEmbeddingService(ABC):
    """Abstract provider-agnostic embedding interface."""

    @abstractmethod
    async def embed_text(self, text: str) -> List[float]:
        """Embeds a single string into a vector embedding."""
        pass

    @abstractmethod
    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embeds a batch of document strings into vector embeddings."""
        pass


class OpenAIEmbeddingService(BaseEmbeddingService):
    """OpenAI / OpenRouter compatible REST API embedding provider."""

    def __init__(
        self,
        api_key: SecretStr | None = None,
        model_name: str | None = None,
        dimension: int | None = None,
        base_url: str = "https://openrouter.ai/api/v1"
    ):
        self.api_key = api_key or settings.OPENROUTER_API_KEY
        self.model_name = model_name or settings.EMBEDDING_MODEL
        self.dimension = dimension or settings.EMBEDDING_DIMENSION
        self.base_url = base_url.rstrip("/")

    async def embed_text(self, text: str) -> List[float]:
        results = await self.embed_documents([text])
        return results[0]

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        # Sanitize empty strings
        sanitized_texts = [t if t.strip() else "empty" for t in texts]

        headers = {
            "Authorization": f"Bearer {self.api_key.get_secret_value()}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "input": sanitized_texts
        }

        # Handle dev mock mode or missing API key gracefully for testing
        if not self.api_key.get_secret_value() or self.api_key.get_secret_value() == "mock_key_for_dev":
            logger.warning("Using mock embedding generator for dev/testing environment.")
            return [[0.05] * self.dimension for _ in texts]

        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                response = await client.post(
                    f"{self.base_url}/embeddings",
                    headers=headers,
                    json=payload
                )
                response.raise_for_status()
                data = response.json()

                embeddings = [item["embedding"] for item in data["data"]]
                
                # Runtime dimension validation
                if embeddings and len(embeddings[0]) != self.dimension:
                    raise RetrievalException(
                        f"Embedding dimension mismatch: expected {self.dimension}, got {len(embeddings[0])}"
                    )
                return embeddings

            except httpx.HTTPError as e:
                logger.error(f"Embedding API request failed: {str(e)}")
                raise RetrievalException(f"Embedding API request failed: {str(e)}")


def get_embedding_service() -> BaseEmbeddingService:
    """Factory function returning configured embedding service instance."""
    return OpenAIEmbeddingService()
