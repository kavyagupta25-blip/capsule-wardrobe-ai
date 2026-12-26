import random
import time
from typing import Callable, TypeVar

from groq import RateLimitError, APIConnectionError, InternalServerError

T = TypeVar("T")


def call_with_groq_retry(
    fn: Callable[[], T],
    max_retries: int = 3,
    base_delay: float = 1.5,
    max_wait: float = 60.0,
) -> T:
    """Retry Groq calls on 429 / transient 5xx using retry-after + jitter."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except RateLimitError as exc:
            # Read Groq's retry-after header if present
            retry_after = None
            response = getattr(exc, "response", None)
            if response is not None and getattr(response, "headers", None):
                raw = response.headers.get("retry-after")
                if raw:
                    try:
                        retry_after = float(raw)
                    except ValueError:
                        retry_after = None

            # If Groq asks us to wait longer than max_wait, it's likely a daily cap—fail fast
            if retry_after is not None and retry_after > max_wait:
                raise

            if attempt >= max_retries:
                raise

            delay = (
                retry_after
                if retry_after is not None
                else base_delay * (2 ** attempt)
            )
            # Add small jitter so parallel uploads don't retry at the exact same moment
            sleep_for = delay + random.uniform(0.1, 0.5)
            print(f"[Groq 429] Attempt {attempt + 1}/{max_retries}. Waiting {sleep_for:.2f}s...")
            time.sleep(sleep_for)

        except (APIConnectionError, InternalServerError):
            if attempt >= max_retries:
                raise
            sleep_for = base_delay * (2 ** attempt) + random.uniform(0.1, 0.5)
            print(f"[Groq 5xx/net] Attempt {attempt + 1}/{max_retries}. Waiting {sleep_for:.2f}s...")
            time.sleep(sleep_for)