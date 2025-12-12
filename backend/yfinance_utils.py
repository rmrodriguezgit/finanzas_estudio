"""
backend/yfinance_utils.py - utilidades para manejar límites de yfinance.
"""

from __future__ import annotations

import time
from typing import Optional

try:  # yfinance 0.2.x expone esta excepción
    from yfinance.shared._exceptions import YFRateLimitError  # type: ignore
except Exception:  # pragma: no cover - fallback para versiones antiguas
    class YFRateLimitError(Exception):
        """Fallback cuando yfinance no expone la excepción."""


def is_rate_limit_error(exc: Exception) -> bool:
    """
    Determinar si una excepción está relacionada con rate limiting.
    """
    if isinstance(exc, YFRateLimitError):
        return True
    message = str(exc).lower()
    indicators = ['rate limit', 'too many requests', '429']
    return any(token in message for token in indicators)


class RateLimitState:
    """
    Pequeño helper para rastrear ventanas de rate limit.
    """

    def __init__(self, cooldown: int = 120):
        self.cooldown = max(0, cooldown)
        self._rate_limited_until: float = 0.0
        self.last_error: Optional[str] = None

    def is_active(self) -> bool:
        """Indica si seguimos dentro de la ventana de limitación."""
        return time.time() < self._rate_limited_until

    def mark(self, exc: Exception):
        """Registrar la ocurrencia de un evento de rate limit."""
        self._rate_limited_until = time.time() + self.cooldown
        self.last_error = str(exc)

    def remaining(self) -> float:
        """Segundos restantes de la ventana activa."""
        return max(0.0, self._rate_limited_until - time.time())


__all__ = ['YFRateLimitError', 'RateLimitState', 'is_rate_limit_error']
