"""Unit and integration tests for Google Sign-In OAuth 2.0 / OIDC protection."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from fastapi.testclient import TestClient

from ring_summarizer.app import create_app
from ring_summarizer.auth import (
    OAUTH_STATE_COOKIE_NAME,
    SESSION_COOKIE_NAME,
    GoogleUserInfo,
    sanitize_next_path,
)
from ring_summarizer.config import Settings

TEST_CLIENT_ID = "1234567890-test.apps.googleusercontent.com"
TEST_CLIENT_SECRET = "google-oauth-test-secret-value"  # noqa: S105
TEST_SESSION_SECRET = "0123456789abcdef0123456789abcdef"  # noqa: S105
TEST_PUBLIC_BASE_URL = "https://ring-digest.example.com"
TEST_ALLOWED_EMAIL = "owner@example.com"


class StubGoogleOAuthClient:
    """In-memory stub implementing `GoogleOAuthClient` for deterministic tests."""

    def __init__(self, userinfo: GoogleUserInfo) -> None:
        self.userinfo = userinfo
        self.calls: list[dict[str, str]] = []

    async def exchange_code_for_userinfo(
        self,
        *,
        code: str,
        redirect_uri: str,
        client_id: str,
        client_secret: str,
    ) -> GoogleUserInfo:
        self.calls.append(
            {
                "code": code,
                "redirect_uri": redirect_uri,
                "client_id": client_id,
                "client_secret": client_secret,
            }
        )
        return self.userinfo


def _make_oauth_settings(tmp_dir: str) -> Settings:
    return Settings(
        data_dir=Path(tmp_dir),
        timezone_name="America/Los_Angeles",
        demo_mode=True,
        google_client_id=TEST_CLIENT_ID,
        google_client_secret=TEST_CLIENT_SECRET,
        session_secret=TEST_SESSION_SECRET,
        allowed_emails=(TEST_ALLOWED_EMAIL,),
        public_base_url=TEST_PUBLIC_BASE_URL,
    )


class GoogleAuthTests(unittest.TestCase):
    def test_settings_guardrails_reject_incomplete_google_oauth_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "GOOGLE_CLIENT_SECRET"):
                Settings(
                    data_dir=Path(tmp),
                    google_client_id=TEST_CLIENT_ID,
                    google_client_secret="",
                    session_secret=TEST_SESSION_SECRET,
                    allowed_emails=(TEST_ALLOWED_EMAIL,),
                )

            with self.assertRaisesRegex(ValueError, "SESSION_SECRET"):
                Settings(
                    data_dir=Path(tmp),
                    google_client_id=TEST_CLIENT_ID,
                    google_client_secret=TEST_CLIENT_SECRET,
                    session_secret="too-short",  # noqa: S106
                    allowed_emails=(TEST_ALLOWED_EMAIL,),
                )

            with self.assertRaisesRegex(ValueError, "ALLOWED_EMAILS"):
                Settings(
                    data_dir=Path(tmp),
                    google_client_id=TEST_CLIENT_ID,
                    google_client_secret=TEST_CLIENT_SECRET,
                    session_secret=TEST_SESSION_SECRET,
                    allowed_emails=(),
                )

            with self.assertRaisesRegex(ValueError, "ALLOWED_EMAILS"):
                Settings.from_env(
                    {
                        "RING_DATA_DIR": tmp,
                        "GOOGLE_CLIENT_ID": TEST_CLIENT_ID,
                        "GOOGLE_CLIENT_SECRET": TEST_CLIENT_SECRET,
                        "SESSION_SECRET": TEST_SESSION_SECRET,
                    }
                )

    def test_sanitize_next_path_prevents_open_redirects(self) -> None:
        self.assertEqual(sanitize_next_path("/reports/2026-12-02"), "/reports/2026-12-02")
        self.assertEqual(sanitize_next_path("https://evil.example/phish"), "/")
        self.assertEqual(sanitize_next_path("//evil.example/phish"), "/")
        self.assertEqual(sanitize_next_path("/\\evil.example"), "/")
        self.assertEqual(sanitize_next_path(None), "/")

    def test_public_health_and_unauthenticated_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubGoogleOAuthClient(
                GoogleUserInfo(email=TEST_ALLOWED_EMAIL, email_verified=True, name="Greg")
            )
            app = create_app(_make_oauth_settings(tmp), google_oauth_client=stub)
            with TestClient(app, base_url=TEST_PUBLIC_BASE_URL) as client:
                health = client.get("/api/health")
                self.assertEqual(health.status_code, 200)

                html_resp = client.get("/reports/2026-12-02", follow_redirects=False)
                self.assertEqual(html_resp.status_code, 302)
                self.assertEqual(
                    html_resp.headers["location"],
                    "/login?next=%2Freports%2F2026-12-02",
                )

                api_resp = client.get("/api/reports/2026-12-02", follow_redirects=False)
                self.assertEqual(api_resp.status_code, 401)

    def test_authorized_google_signin_happy_path_and_logout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubGoogleOAuthClient(
                GoogleUserInfo(email=TEST_ALLOWED_EMAIL, email_verified=True, name="Greg")
            )
            app = create_app(_make_oauth_settings(tmp), google_oauth_client=stub)
            with TestClient(app, base_url=TEST_PUBLIC_BASE_URL) as client:
                login_resp = client.get(
                    "/auth/google/login?next=/reports/2026-12-02",
                    follow_redirects=False,
                )
                self.assertEqual(login_resp.status_code, 302)
                self.assertIn(OAUTH_STATE_COOKIE_NAME, client.cookies)

                location = login_resp.headers["location"]
                parsed = urlparse(location)
                self.assertEqual(parsed.netloc, "accounts.google.com")
                qs = parse_qs(parsed.query)
                self.assertEqual(
                    qs["redirect_uri"],
                    [f"{TEST_PUBLIC_BASE_URL}/auth/google/callback"],
                )
                state = qs["state"][0]

                cb_resp = client.get(
                    f"/auth/google/callback?code=auth-code-123&state={state}",
                    follow_redirects=False,
                )
                self.assertEqual(cb_resp.status_code, 302)
                self.assertEqual(cb_resp.headers["location"], "/reports/2026-12-02")
                self.assertIn(SESSION_COOKIE_NAME, client.cookies)
                self.assertEqual(len(stub.calls), 1)
                self.assertEqual(
                    stub.calls[0]["redirect_uri"],
                    f"{TEST_PUBLIC_BASE_URL}/auth/google/callback",
                )

                html_resp = client.get("/reports/2026-12-02")
                self.assertEqual(html_resp.status_code, 200)
                self.assertIn(TEST_ALLOWED_EMAIL, html_resp.text)
                self.assertIn("Sign out", html_resp.text)

                md_resp = client.get("/reports/2026-12-02.md")
                self.assertEqual(md_resp.status_code, 200)
                self.assertIn("# Daily activity — 2026-12-02", md_resp.text)

                api_resp = client.get("/api/reports/2026-12-02")
                self.assertEqual(api_resp.status_code, 200)
                self.assertEqual(api_resp.json()["date_str"], "2026-12-02")

                logout_resp = client.post("/logout", follow_redirects=False)
                self.assertEqual(logout_resp.status_code, 302)
                self.assertEqual(logout_resp.headers["location"], "/login")
                self.assertIsNone(client.cookies.get(SESSION_COOKIE_NAME))

                after_logout = client.get("/", follow_redirects=False)
                self.assertEqual(after_logout.status_code, 302)
                self.assertEqual(after_logout.headers["location"], "/login")

    def test_unauthorized_and_unverified_accounts_receive_403_and_no_session(self) -> None:
        cases = [
            GoogleUserInfo(email="someone-else@gmail.com", email_verified=True, name="Other"),
            GoogleUserInfo(email=TEST_ALLOWED_EMAIL, email_verified=False, name="Unverified"),
        ]
        for userinfo in cases:
            with self.subTest(email=userinfo.email, email_verified=userinfo.email_verified):
                with tempfile.TemporaryDirectory() as tmp:
                    stub = StubGoogleOAuthClient(userinfo)
                    app = create_app(_make_oauth_settings(tmp), google_oauth_client=stub)
                    with TestClient(app, base_url=TEST_PUBLIC_BASE_URL) as client:
                        login_resp = client.get("/auth/google/login", follow_redirects=False)
                        state = parse_qs(urlparse(login_resp.headers["location"]).query)["state"][0]

                        cb_resp = client.get(
                            f"/auth/google/callback?code=auth-code-456&state={state}",
                            follow_redirects=False,
                        )
                        self.assertEqual(cb_resp.status_code, 403)
                        self.assertIn("Access Denied", cb_resp.text)
                        self.assertIsNone(client.cookies.get(SESSION_COOKIE_NAME))

                        index_resp = client.get("/", follow_redirects=False)
                        self.assertEqual(index_resp.status_code, 302)
                        self.assertEqual(index_resp.headers["location"], "/login")

    def test_mismatched_state_returns_400_and_tampered_session_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stub = StubGoogleOAuthClient(
                GoogleUserInfo(email=TEST_ALLOWED_EMAIL, email_verified=True, name="Greg")
            )
            app = create_app(_make_oauth_settings(tmp), google_oauth_client=stub)
            with TestClient(app, base_url=TEST_PUBLIC_BASE_URL) as client:
                client.get("/auth/google/login", follow_redirects=False)

                bad_state_resp = client.get(
                    "/auth/google/callback?code=auth-code-789&state=wrong-state",
                    follow_redirects=False,
                )
                self.assertEqual(bad_state_resp.status_code, 400)
                self.assertEqual(len(stub.calls), 0)

                client.cookies.set(SESSION_COOKIE_NAME, "tampered.signature")
                index_resp = client.get("/", follow_redirects=False)
                self.assertEqual(index_resp.status_code, 302)
                self.assertEqual(index_resp.headers["location"], "/login")


if __name__ == "__main__":
    unittest.main()
