"""Google Sign-In (OAuth 2.0 / OIDC) and signed-cookie session helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import secrets
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx
from fastapi import Request

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"  # noqa: S105
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

SESSION_COOKIE_NAME = "ring_session"
OAUTH_STATE_COOKIE_NAME = "ring_oauth_state"

SESSION_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days
OAUTH_STATE_TTL_SECONDS = 60 * 10  # 10 minutes


@dataclass(frozen=True, slots=True)
class GoogleUserInfo:
    email: str
    email_verified: bool
    name: str = ""


class GoogleOAuthError(RuntimeError):
    """Raised when Google token exchange or userinfo lookup fails."""


class GoogleOAuthClient(Protocol):
    async def exchange_code_for_userinfo(
        self,
        *,
        code: str,
        redirect_uri: str,
        client_id: str,
        client_secret: str,
    ) -> GoogleUserInfo: ...


class HttpxGoogleOAuthClient:
    """Default Google OAuth 2.0 client using `httpx.AsyncClient`."""

    async def exchange_code_for_userinfo(
        self,
        *,
        code: str,
        redirect_uri: str,
        client_id: str,
        client_secret: str,
    ) -> GoogleUserInfo:
        async with httpx.AsyncClient(timeout=15.0) as client:
            token_resp = await client.post(
                GOOGLE_TOKEN_URL,
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect_uri,
                    "grant_type": "authorization_code",
                },
                headers={"Accept": "application/json"},
            )
            if token_resp.status_code != 200:
                raise GoogleOAuthError(
                    f"Google token exchange failed with HTTP {token_resp.status_code}."
                )
            token_data = token_resp.json()
            access_token = token_data.get("access_token")
            if not isinstance(access_token, str) or not access_token:
                raise GoogleOAuthError("Google token response did not include an access_token.")

            userinfo_resp = await client.get(
                GOOGLE_USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if userinfo_resp.status_code != 200:
                raise GoogleOAuthError(
                    f"Google userinfo lookup failed with HTTP {userinfo_resp.status_code}."
                )
            info = userinfo_resp.json()
            email = str(info.get("email") or "").strip().lower()
            email_verified = bool(info.get("email_verified", False))
            name = str(info.get("name") or "").strip()
            if not email:
                raise GoogleOAuthError("Google userinfo response did not include an email.")
            return GoogleUserInfo(email=email, email_verified=email_verified, name=name)


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode((encoded + padding).encode("ascii"))


def sign_payload(payload: dict[str, Any], secret: str, *, ttl_seconds: int) -> str:
    """Create a compact HMAC-SHA256 signed token with an expiration timestamp."""
    body = dict(payload)
    body["exp"] = int(time.time()) + ttl_seconds
    raw_json = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    encoded = _b64url_encode(raw_json)
    sig = hmac.new(secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
    return f"{encoded}.{_b64url_encode(sig)}"


def verify_payload(token: str, secret: str) -> dict[str, Any] | None:
    """Verify signature and expiration of a signed token; returns None if invalid or expired."""
    if not token or "." not in token or not secret:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    encoded, provided_sig = parts
    expected_sig = _b64url_encode(
        hmac.new(secret.encode("utf-8"), encoded.encode("ascii"), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(provided_sig, expected_sig):
        return None
    try:
        data = json.loads(_b64url_decode(encoded).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    exp = data.get("exp")
    if not isinstance(exp, int) or exp < int(time.time()):
        return None
    return data


def sanitize_next_path(raw: str | None) -> str:
    """Allow only safe relative app paths to prevent open redirects."""
    if not raw:
        return "/"
    candidate = raw.strip()
    if (
        not candidate.startswith("/")
        or candidate.startswith("//")
        or candidate.startswith("/\\")
        or "\r" in candidate
        or "\n" in candidate
    ):
        return "/"
    return candidate


def is_secure_request(request: Request, public_base_url: str = "") -> bool:
    """Detect HTTPS either directly or behind a TLS-terminating proxy such as Fly.io."""
    if public_base_url.strip().lower().startswith("https://"):
        return True
    forwarded_proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if forwarded_proto == "https":
        return True
    return request.url.scheme == "https"


def build_google_redirect_uri(request: Request, public_base_url: str = "") -> str:
    """Compute the exact OAuth callback URI registered in Google Cloud Console."""
    base = public_base_url.strip().rstrip("/")
    if base:
        return f"{base}/auth/google/callback"
    callback_url = str(request.url_for("auth_google_callback"))
    if is_secure_request(request) and callback_url.startswith("http://"):
        return "https://" + callback_url.removeprefix("http://")
    return callback_url


def build_google_authorize_url(
    *,
    client_id: str,
    redirect_uri: str,
    state: str,
) -> str:
    params = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_URL}?{urlencode(params)}"


def new_oauth_state() -> str:
    return secrets.token_urlsafe(32)


def render_login_html(*, next_path: str = "/", error_message: str | None = None) -> str:
    safe_next = sanitize_next_path(next_path)
    login_href = f"/auth/google/login?{urlencode({'next': safe_next})}"
    err_block = (
        f'<div class="alert-error">{html.escape(error_message)}</div>'
        if error_message
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Sign in &mdash; ring-summarizer</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #0f172a; --panel: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --err: #ef4444;
    }}
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text);
      margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 1.5rem;
    }}
    .card {{
      width: 100%; max-width: 400px; background: var(--panel);
      border: 1px solid var(--border); border-radius: 14px; padding: 2rem;
      box-sizing: border-box; text-align: center;
    }}
    h1 {{ font-size: 1.35rem; margin: 0 0 0.5rem; }}
    p {{ color: var(--muted); font-size: 0.92rem; margin: 0 0 1.5rem; line-height: 1.5; }}
    .btn-google {{
      display: inline-flex; align-items: center; justify-content: center; gap: 0.65rem;
      width: 100%; padding: 0.75rem 1rem; border-radius: 10px;
      background: #ffffff; color: #0f172a; font-weight: 600; font-size: 0.95rem;
      text-decoration: none; border: 1px solid #cbd5e1; box-sizing: border-box;
    }}
    .btn-google:hover {{ background: #f8fafc; }}
    .alert-error {{
      background: rgba(239,68,68,0.18); border: 1px solid var(--err);
      padding: 0.75rem 0.9rem; border-radius: 8px; margin-bottom: 1.25rem;
      font-size: 0.88rem; text-align: left;
    }}
  </style>
</head>
<body>
  <main class="card">
    <h1>ring-summarizer</h1>
    <p>
      Private single-household camera digest. Sign in with an authorized Google account to continue.
    </p>
    {err_block}
    <a class="btn-google" href="{html.escape(login_href)}">Sign in with Google</a>
  </main>
</body>
</html>"""


def render_forbidden_html(*, email: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Access Denied &mdash; ring-summarizer</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #0f172a; --panel: #1e293b; --border: #334155;
      --text: #f1f5f9; --muted: #94a3b8; --err: #ef4444;
    }}
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text);
      margin: 0; min-height: 100vh; display: grid; place-items: center; padding: 1.5rem;
    }}
    .card {{
      width: 100%; max-width: 420px; background: var(--panel);
      border: 1px solid var(--err); border-radius: 14px; padding: 2rem;
      box-sizing: border-box; text-align: center;
    }}
    h1 {{ font-size: 1.3rem; margin: 0 0 0.65rem; color: #fca5a5; }}
    p {{ color: var(--muted); font-size: 0.92rem; margin: 0 0 1.4rem; line-height: 1.5; }}
    .pill {{
      display: inline-block; padding: 0.55rem 1rem; border-radius: 8px;
      background: #0f172a; color: var(--text); text-decoration: none;
      border: 1px solid var(--border); font-size: 0.9rem;
    }}
  </style>
</head>
<body>
  <main class="card">
    <h1>Access Denied</h1>
    <p>
      <strong>{html.escape(email)}</strong> is not authorized to view this household's Ring digest.
    </p>
    <a class="pill" href="/auth/google/login">Try a different Google account</a>
  </main>
</body>
</html>"""
