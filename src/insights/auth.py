"""Per-tenant API keys.

Tenant isolation in the store is not enough if anyone can call
`/tenants/<someone-else>/...`: the caller has to prove which tenant it is.
Each key is bound to one tenant; the API compares SHA-256 digests in constant
time and never keeps the plain keys after startup.

Keys come from `TENANT_API_KEYS`, for example `cafe-aurora:<key>,hotel-mar:<key>`.
Without it, every tenant route answers 401 (deny by default).
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os

log = logging.getLogger("insights.auth")


def _digest(key: str) -> bytes:
    return hashlib.sha256(key.encode()).digest()


class TenantKeys:
    def __init__(self, keys: dict[str, str]) -> None:
        short = [t for t, k in keys.items() if len(k) < 24]
        if short:
            raise ValueError(f"API keys must have at least 24 characters (tenants: {', '.join(sorted(short))})")
        self._digests = {tenant: _digest(key) for tenant, key in keys.items()}
        if not self._digests:
            log.warning("TENANT_API_KEYS is empty: every tenant route will answer 401")

    @classmethod
    def from_env(cls, value: str | None = None) -> TenantKeys:
        raw = os.getenv("TENANT_API_KEYS", "") if value is None else value
        pairs = [p.split(":", 1) for p in raw.split(",") if p.strip()]
        if any(len(p) != 2 or not p[0].strip() or not p[1].strip() for p in pairs):
            raise ValueError("TENANT_API_KEYS must look like tenant:key,tenant:key")
        return cls({t.strip(): k.strip() for t, k in pairs})

    def allows(self, tenant_id: str, key: str | None) -> bool:
        expected = self._digests.get(tenant_id)
        # Compare against a dummy digest when the tenant is unknown, so timing does not reveal tenants.
        ok = hmac.compare_digest(expected or _digest("unknown-tenant"), _digest(key or ""))
        return ok and expected is not None and bool(key)
