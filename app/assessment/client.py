import asyncio
import httpx
from typing import Optional

from app.core.config import settings
from app.core.logging import logger
from app.assessment.exceptions import (
    AssessmentError,
    AssessmentTimeoutError,
    AssessmentAuthenticationError,
    AssessmentNotFoundError,
    AssessmentUnavailableError,
    AssessmentInvalidRequestError
)
from app.assessment.schemas import ReportContextResponse, AggregateStatsResponse


class AssessmentAPIClient:
    """Client for the external Assessment API."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_secret: Optional[str] = None,
        timeout: float = 10.0,
        max_retries: int = 3
    ):
        self.base_url = (base_url or settings.ASSESSMENT_API_BASE_URL).rstrip("/")
        self.api_secret = api_secret or settings.ASSESSMENT_API_SECRET.get_secret_value()
        self.timeout = timeout
        self.max_retries = max_retries

    def _get_headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_secret}",
            "Content-Type": "application/json"
        }

    async def get_report_context(self, contact_id: str) -> ReportContextResponse:
        """Fetch the assessment report context for a contact."""
        url = f"{self.base_url}/chat/report-context"
        payload = {"contactId": contact_id}

        return await self._execute_request(
            method="POST",
            url=url,
            json=payload,
            response_model=ReportContextResponse
        )

    async def get_aggregate_stats(
        self,
        company_size: Optional[str] = None,
        company_industry: Optional[str] = None
    ) -> AggregateStatsResponse:
        """Fetch benchmark aggregate stats."""
        url = f"{self.base_url}/chat/aggregate-stats"
        params = {}
        if company_size:
            params["company_size"] = company_size
        if company_industry:
            params["company_industry"] = company_industry

        return await self._execute_request(
            method="GET",
            url=url,
            params=params,
            response_model=AggregateStatsResponse
        )

    async def _execute_request(
        self,
        method: str,
        url: str,
        response_model,
        **kwargs
    ):
        last_error = None
        for attempt in range(self.max_retries):
            try:
                return await self._attempt_request(method, url, response_model, **kwargs)
            except (AssessmentUnavailableError, AssessmentTimeoutError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    delay = min(2 ** attempt, 10)
                    logger.warning(
                        f"Assessment API request failed (attempt {attempt + 1}/{self.max_retries}), "
                        f"retrying in {delay}s: {e.message}"
                    )
                    await asyncio.sleep(delay)
                else:
                    raise
            except (AssessmentAuthenticationError, AssessmentInvalidRequestError, AssessmentNotFoundError):
                raise

        if last_error:
            raise last_error
        raise AssessmentError("Max retries exceeded without success")

    async def _attempt_request(
        self,
        method: str,
        url: str,
        response_model,
        **kwargs
    ):
        kwargs["headers"] = self._get_headers()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            try:
                response = await client.request(method, url, **kwargs)
                response.raise_for_status()
                data = response.json()
                return response_model(**data)
            except httpx.TimeoutException:
                raise AssessmentTimeoutError(
                    "Assessment API request timed out",
                    details={"timeout": self.timeout, "url": url}
                )
            except httpx.HTTPStatusError as e:
                self._handle_http_error(e)
            except httpx.RequestError as e:
                raise AssessmentUnavailableError(
                    f"Assessment API connection error: {str(e)}",
                    details={"error_type": type(e).__name__, "url": url}
                )
            except Exception as e:
                logger.exception(f"Unexpected Assessment API error: {e}")
                raise AssessmentError(
                    f"Unexpected Assessment API error: {str(e)}",
                    details={"error_type": type(e).__name__, "url": url}
                )

    def _handle_http_error(self, error: httpx.HTTPStatusError):
        status_code = error.response.status_code
        url = str(error.request.url)

        if status_code == 401 or status_code == 403:
            raise AssessmentAuthenticationError(
                "Assessment API authentication failed",
                details={"status_code": status_code, "url": url}
            )
        elif status_code == 404:
            raise AssessmentNotFoundError(
                "Assessment report not found",
                details={"status_code": status_code, "url": url}
            )
        elif status_code >= 500:
            raise AssessmentUnavailableError(
                f"Assessment API server error: {status_code}",
                details={"status_code": status_code, "url": url}
            )
        elif status_code >= 400:
            raise AssessmentInvalidRequestError(
                f"Assessment API client error: {status_code}",
                details={"status_code": status_code, "url": url}
            )
        else:
            raise AssessmentError(
                f"Unexpected Assessment API HTTP error: {status_code}",
                details={"status_code": status_code, "url": url}
            )
