"""Small security helpers shared by the HTTP and WebSocket auth paths."""
from __future__ import annotations

import hmac


def tokens_match(provided: str, expected: str) -> bool:
    """Constant-time token comparison that tolerates non-ASCII input.

    ``hmac.compare_digest`` needs ASCII-only ``str`` (or bytes), otherwise it
    raises ``TypeError``; encoding both sides to UTF-8 avoids that while keeping
    the comparison constant-time. An empty expected token never matches: the
    caller treats "no token configured" as "auth disabled" explicitly rather
    than relying on this helper.
    """
    if not expected:
        return False
    try:
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))
    except (AttributeError, TypeError):
        return False
