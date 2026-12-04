"""FastAPI single-household web digest, JSON API, and background scheduler (§4.4.3)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import html
import secrets
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlencode
from zoneinfo import ZoneInfo

from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse

from ring_summarizer.auth import (
    OAUTH_STATE_COOKIE_NAME,
    OAUTH_STATE_TTL_SECONDS,
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    GoogleOAuthClient,
    GoogleOAuthError,
    HttpxGoogleOAuthClient,
    build_google_authorize_url,
    build_google_redirect_uri,
    is_secure_request,
    new_oauth_state,
    render_forbidden_html,
    render_login_html,
    sanitize_next_path,
    sign_payload,
    verify_payload,
)
from ring_summarizer.cli import build_ring_adapter, build_vision_describer
from ring_summarizer.config import Settings
from ring_summarizer.demo_seed import seed_synthetic_household_day
from ring_summarizer.ingest import IngestCoordinator
from ring_summarizer.logging_guard import (
    configure_redacted_library_loggers,
    configure_redacted_logging,
)
from ring_summarizer.report import DailyActivityReport, build_daily_report, write_daily_report_file
from ring_summarizer.retention import run_retention_cleanup
from ring_summarizer.ring_adapter import LivePythonRingAdapter, SyntheticDemoRingAdapter
from ring_summarizer.store import EventStore
from ring_summarizer.token_store import EncryptedTokenStore

HIDDEN_DASHBOARD_NULL_REASONS: frozenset[str] = frozenset(
    {
        "vision_disabled_and_no_ring_llm_push",
        "history_poll_no_push",
    }
)


def _filter_dashboard_markdown(markdown: str) -> str:
    """Remove suppressed `no description available (...)` lines and empty camera sections."""
    suppressed_tokens = tuple(
        f"no description available ({reason})" for reason in HIDDEN_DASHBOARD_NULL_REASONS
    )
    lines = markdown.splitlines()
    filtered: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if (
            line.startswith("## ")
            and not line.startswith("## Overnight & notable")
            and not line.startswith("## Totals across cameras")
        ):
            section_bullets: list[str] = []
            j = idx + 1
            while j < len(lines) and not lines[j].startswith("## "):
                candidate = lines[j]
                if candidate.startswith("- "):
                    if not any(tok in candidate for tok in suppressed_tokens):
                        section_bullets.append(candidate)
                j += 1
            if section_bullets:
                filtered.append(line)
                filtered.extend(section_bullets)
                filtered.append("")
            idx = j
            continue
        if any(tok in line for tok in suppressed_tokens):
            idx += 1
            continue
        filtered.append(line)
        idx += 1
    return "\n".join(filtered)


def _render_dashboard_html(
    report: DailyActivityReport,
    available_dates: list[str],
    health: dict[str, Any],
    *,
    signed_in_email: str | None = None,
) -> str:
    escaped_md = html.escape(_filter_dashboard_markdown(report.markdown))
    date_links = " ".join(
        f'<a class="pill {"active" if d == report.date_str else ""}" '
        f'href="/reports/{html.escape(d)}">{html.escape(d)}</a>'
        for d in available_dates
    )
    status_badge = html.escape(str(health.get("status", "ok")).upper())
    reauth_banner = ""
    if health.get("reauth_required"):
        reauth_banner = (
            '<div class="alert-error"><strong>Ring Re-Auth Required:</strong> '
            f"{html.escape(str(health.get('reauth_message') or ''))}</div>"
        )
    elif health.get("push_silence_warning"):
        reauth_banner = (
            '<div class="alert-warn"><strong>Push Silence Warning:</strong> '
            "History polling found new events while FCM pushes have been silent. "
            "Falling back to silent frame vision (`ffmpeg -an`).</div>"
        )

    camera_cards: list[str] = []
    for section in report.cameras:
        rows = []
        for entry in section.entries:
            if not entry.description and entry.null_reason in HIDDEN_DASHBOARD_NULL_REASONS:
                continue
            badge_cls = (
                "src-ring"
                if entry.source == "ring-native"
                else ("src-vision" if entry.source == "own-vision" else "src-none")
            )
            badge_lbl = (
                "Ring AI"
                if entry.source == "ring-native"
                else (
                    "Own Vision (Silent Frame)"
                    if entry.source == "own-vision"
                    else "Metadata Only"
                )
            )
            body_txt = (
                html.escape(entry.description)
                if entry.description
                else (
                    f"<em>Motion ({html.escape(entry.detection_type)}) — "
                    "no description available "
                    f"({html.escape(entry.null_reason or 'n/a')}).</em>"
                )
            )
            collapse_tag = (
                f' <span class="collapse-note">collapsed {entry.collapsed_count} events</span>'
                if entry.collapsed_count > 1
                else ""
            )
            rows.append(
                f'<li><span class="time">{entry.start_local.strftime("%H:%M")}</span>'
                f'<span class="badge {badge_cls}">{badge_lbl}</span>'
                f'<span class="det">{html.escape(entry.detection_type)}</span>'
                f'<span class="desc">{body_txt}{collapse_tag}</span></li>'
            )
        if rows:
            camera_cards.append(
                f'<section class="card"><h2>{html.escape(section.camera_name)} '
                f'<small>({section.raw_event_count} raw events)</small></h2>'
                f'<ul class="timeline">{"".join(rows)}</ul></section>'
            )

    heur_items = (
        "".join(f"<li>{html.escape(h.summary)}</li>" for h in report.heuristic_findings)
        if report.heuristic_findings
        else "<li>None flagged for this day.</li>"
    )

    empty_card = (
        '<section class="card"><p>No camera events recorded for this date.</p></section>'
    )
    cards_html = "".join(camera_cards) if camera_cards else empty_card
    spike_status = html.escape(str(health.get("spike_gate_status")))
    ring_total = report.totals_by_source.get("ring-native", 0)
    vision_total = report.totals_by_source.get("own-vision", 0)

    auth_controls = (
        f'<span class="meta">{html.escape(signed_in_email)}</span>'
        '<form method="post" action="/logout" style="margin:0;">'
        '<button type="submit" class="pill" style="cursor:pointer;">Sign out</button></form>'
        if signed_in_email
        else ""
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>ring-summarizer — {html.escape(report.date_str)}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #f1f5f9; --muted: #94a3b8;
      --ring: #0ea5e9; --vision: #10b981; --none: #64748b; --warn: #f59e0b; --err: #ef4444;
    }}
    body {{
      font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg); color: var(--text);
      margin: 0; padding: 1.5rem; line-height: 1.5;
    }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between;
      align-items: center; gap: 1rem; margin-bottom: 1.25rem;
    }}
    h1 {{ font-size: 1.45rem; margin: 0; }}
    .meta {{ color: var(--muted); font-size: 0.88rem; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 1.25rem; }}
    .pill {{
      padding: 0.3rem 0.7rem; border-radius: 999px; background: var(--panel);
      color: var(--text); text-decoration: none; border: 1px solid var(--border);
      font-size: 0.85rem;
    }}
    .pill.active {{ border-color: var(--ring); background: rgba(14,165,233,0.18); }}
    .kpis {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 0.75rem; margin-bottom: 1.25rem;
    }}
    .kpi {{
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 10px; padding: 0.85rem 1rem;
    }}
    .kpi .val {{ font-size: 1.35rem; font-weight: 700; }}
    .kpi .lbl {{ font-size: 0.8rem; color: var(--muted); }}
    .card {{
      background: var(--panel); border: 1px solid var(--border);
      border-radius: 12px; padding: 1.1rem 1.25rem; margin-bottom: 1rem;
    }}
    .card h2 {{ margin-top: 0; font-size: 1.1rem; }}
    .card h2 small {{ color: var(--muted); font-weight: 400; }}
    ul.timeline {{ list-style: none; padding: 0; margin: 0; }}
    ul.timeline li {{
      display: flex; flex-wrap: wrap; align-items: baseline; gap: 0.55rem;
      padding: 0.55rem 0; border-top: 1px solid var(--border);
    }}
    .time {{
      font-family: ui-monospace, monospace; font-size: 0.88rem;
      color: var(--muted); min-width: 3.1rem;
    }}
    .badge {{ font-size: 0.73rem; font-weight: 600; padding: 0.15rem 0.5rem; border-radius: 6px; }}
    .src-ring {{ background: rgba(14,165,233,0.2); color: #7dd3fc; }}
    .src-vision {{ background: rgba(16,185,129,0.2); color: #6ee7b7; }}
    .src-none {{ background: rgba(100,116,139,0.25); color: #cbd5e1; }}
    .det {{
      font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em;
      color: var(--muted); min-width: 4.4rem;
    }}
    .collapse-note {{ font-size: 0.78rem; color: var(--warn); }}
    .alert-error {{
      background: rgba(239,68,68,0.18); border: 1px solid var(--err);
      padding: 0.85rem 1rem; border-radius: 10px; margin-bottom: 1rem;
    }}
    .alert-warn {{
      background: rgba(245,158,11,0.18); border: 1px solid var(--warn);
      padding: 0.85rem 1rem; border-radius: 10px; margin-bottom: 1rem;
    }}
    pre {{
      background: #0b1120; border: 1px solid var(--border); border-radius: 8px;
      padding: 1rem; overflow-x: auto; font-size: 0.83rem; white-space: pre-wrap;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header>
      <div>
        <h1>ring-summarizer &mdash; {html.escape(report.date_str)}</h1>
        <div class="meta">
          Single-household read-only digest &bull; No audio (<code>ffmpeg -an</code>)
          &bull; No facial ID &bull; Health: <strong>{status_badge}</strong>
          (Spike gate: <code>{spike_status}</code>)
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
        <a class="pill" href="/reports/{html.escape(report.date_str)}.md">Raw Markdown</a>
        {auth_controls}
      </div>
    </header>
    {reauth_banner}
    <nav class="pills">{date_links}</nav>
    <div class="kpis">
      <div class="kpi">
        <div class="val">{report.total_raw_events}</div>
        <div class="lbl">Raw Ring Events (Reconciled)</div>
      </div>
      <div class="kpi">
        <div class="val">{ring_total}</div>
        <div class="lbl">[Ring] Native LLM Sentences</div>
      </div>
      <div class="kpi">
        <div class="val">{vision_total}</div>
        <div class="lbl">[Own Vision] Silent-Frame Sentences</div>
      </div>
      <div class="kpi">
        <div class="val">{len(report.heuristic_findings)}</div>
        <div class="lbl">Heuristic Inferences</div>
      </div>
    </div>
    {cards_html}
    <section class="card">
      <h2>
        Overnight &amp; Notable
        <small>(Heuristic Inferences &mdash; Separate from Observations)</small>
      </h2>
      <ul>{heur_items}</ul>
    </section>
    <section class="card">
      <h2>Deterministic &sect;4.2 Markdown Output</h2>
      <pre>{escaped_md}</pre>
    </section>
  </div>
</body>
</html>"""


asynccontextmanager_lifespan = contextlib.asynccontextmanager


class _LoginRedirectException(Exception):
    def __init__(self, next_path: str) -> None:
        self.next_path = sanitize_next_path(next_path)


def create_app(
    settings: Settings | None = None,
    *,
    google_oauth_client: GoogleOAuthClient | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    cfg.ensure_dirs()
    oauth_client: GoogleOAuthClient = google_oauth_client or HttpxGoogleOAuthClient()

    if cfg.token_encryption_key and cfg.initial_refresh_token:
        token_store = EncryptedTokenStore(cfg.token_path, cfg.token_encryption_key)
        if not token_store.exists():
            token_store.save_token(cfg.initial_refresh_token, is_rotation=False)

    store = EventStore(cfg.db_path)
    adapter = build_ring_adapter(cfg)
    coordinator = IngestCoordinator(
        settings=cfg,
        store=store,
        ring_adapter=adapter,
        vision_describer=build_vision_describer(cfg),
    )

    if (
        cfg.demo_mode
        and isinstance(adapter, SyntheticDemoRingAdapter)
        and not store.list_available_dates(timezone_name=cfg.timezone_name)
    ):
        seed_synthetic_household_day(
            coordinator=coordinator,
            adapter=adapter,
            store=store,
            date_str="2026-12-02",
            timezone_name=cfg.timezone_name,
        )

    async def _background_maintenance_loop() -> None:
        app_logger = configure_redacted_logging()
        if isinstance(adapter, LivePythonRingAdapter):
            configure_redacted_library_loggers()

        last_generated_for: str | None = None
        while True:
            if isinstance(adapter, LivePythonRingAdapter) and not adapter.is_push_listener_running:
                try:
                    started = await adapter.start_push_listener(coordinator.handle_push_payload)
                    app_logger.info(
                        "Live Ring FCM push listener initialized (started=%s).", started
                    )
                except Exception as exc:  # noqa: BLE001
                    app_logger.warning(
                        "Failed to start Ring FCM push listener (%s: %s); will retry next cycle.",
                        type(exc).__name__,
                        str(exc),
                    )
            try:
                polled = await coordinator.async_poll_history_once()
                if polled:
                    app_logger.info("History poll ingested %d new Ring events.", polled)
                await coordinator.async_run_vision_fallback_once()

                now_local = datetime.now(tz=ZoneInfo(cfg.timezone_name))
                yesterday_str = (now_local - timedelta(days=1)).strftime("%Y-%m-%d")
                if (
                    now_local.hour == cfg.report_cron_hour
                    and now_local.minute >= cfg.report_cron_minute
                    and last_generated_for != yesterday_str
                ):
                    day_events = store.list_events_for_local_date(
                        yesterday_str, timezone_name=cfg.timezone_name
                    )
                    rep = build_daily_report(
                        day_events,
                        date_str=yesterday_str,
                        timezone_name=cfg.timezone_name,
                    )
                    write_daily_report_file(rep, cfg.reports_dir)
                    run_retention_cleanup(
                        store=store,
                        media_dir=cfg.media_dir,
                        reports_dir=cfg.reports_dir,
                        retention_days_events=cfg.retention_days_events,
                        retention_days_media=cfg.retention_days_media,
                        now=datetime.now(tz=UTC),
                    )
                    last_generated_for = yesterday_str
            except Exception as exc:  # noqa: BLE001
                if type(exc).__name__ == "AuthenticationError":
                    coordinator.resilience.record_auth_failure(401)
                app_logger.warning(
                    "Background maintenance cycle failed (%s: %s); retrying after poll interval.",
                    type(exc).__name__,
                    str(exc),
                )
            await asyncio.sleep(cfg.history_poll_interval_seconds)

    @asynccontextmanager_lifespan
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        task = asyncio.create_task(_background_maintenance_loop())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            if isinstance(adapter, LivePythonRingAdapter):
                await adapter.async_close()

    app = FastAPI(
        title="ring-summarizer",
        version="0.1.0",
        description="Single-household daily activity digest from Ring AI Video Descriptions.",
        lifespan=lifespan,
    )
    app.state.settings = cfg
    app.state.store = store
    app.state.coordinator = coordinator

    @app.exception_handler(_LoginRedirectException)
    async def _handle_login_redirect(
        _request: Request, exc: _LoginRedirectException
    ) -> RedirectResponse:
        qs = urlencode({"next": exc.next_path}) if exc.next_path != "/" else ""
        location = f"/login?{qs}" if qs else "/login"
        return RedirectResponse(url=location, status_code=status.HTTP_302_FOUND)

    def _get_signed_in_session_email(request: Request) -> str | None:
        if not cfg.google_oauth_enabled:
            return None
        raw_cookie = request.cookies.get(SESSION_COOKIE_NAME, "")
        payload = verify_payload(raw_cookie, cfg.session_secret)
        if not payload:
            return None
        email = str(payload.get("email") or "").strip().lower()
        if email and email in cfg.allowed_emails:
            return email
        return None

    def _resolve_auth_identity(
        request: Request,
        token: str | None = Query(default=None),
    ) -> tuple[bool, str | None]:
        expected_token = cfg.household_auth_token.strip()
        if not cfg.google_oauth_enabled and not expected_token:
            return True, None

        if expected_token:
            auth_header = request.headers.get("Authorization", "")
            bearer = (
                auth_header.removeprefix("Bearer ").strip()
                if auth_header.startswith("Bearer ")
                else ""
            )
            provided = bearer or (token or "")
            if provided and secrets.compare_digest(provided, expected_token):
                return True, None

        session_email = _get_signed_in_session_email(request)
        if session_email:
            return True, session_email

        return False, None

    def verify_api_auth(
        request: Request,
        token: str | None = Query(default=None),
    ) -> str | None:
        ok, email = _resolve_auth_identity(request, token)
        if not ok:
            detail = (
                "Authentication required."
                if cfg.google_oauth_enabled
                else "Valid HOUSEHOLD_AUTH_TOKEN required."
            )
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=detail,
            )
        return email

    def verify_web_auth(
        request: Request,
        token: str | None = Query(default=None),
    ) -> str | None:
        ok, email = _resolve_auth_identity(request, token)
        if not ok:
            if cfg.google_oauth_enabled:
                next_path = request.url.path
                if request.url.query:
                    next_path = f"{next_path}?{request.url.query}"
                raise _LoginRedirectException(next_path=next_path)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Valid HOUSEHOLD_AUTH_TOKEN required.",
            )
        return email

    @app.get("/login", response_class=HTMLResponse)
    def get_login(
        request: Request,
        next: str | None = Query(default=None),  # noqa: A002
        error: str | None = Query(default=None),
    ) -> Response:
        safe_next = sanitize_next_path(next)
        if not cfg.google_oauth_enabled:
            return RedirectResponse(url=safe_next, status_code=status.HTTP_302_FOUND)
        if _get_signed_in_session_email(request):
            return RedirectResponse(url=safe_next, status_code=status.HTTP_302_FOUND)
        return HTMLResponse(render_login_html(next_path=safe_next, error_message=error))

    @app.get("/auth/google/login")
    def auth_google_login(
        request: Request,
        next: str | None = Query(default=None),  # noqa: A002
    ) -> RedirectResponse:
        if not cfg.google_oauth_enabled:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Google Sign-In is not configured.",
            )
        state = new_oauth_state()
        safe_next = sanitize_next_path(next)
        redirect_uri = build_google_redirect_uri(request, cfg.public_base_url)
        authorize_url = build_google_authorize_url(
            client_id=cfg.google_client_id,
            redirect_uri=redirect_uri,
            state=state,
        )
        signed_state = sign_payload(
            {"state": state, "next": safe_next},
            cfg.session_secret,
            ttl_seconds=OAUTH_STATE_TTL_SECONDS,
        )
        response = RedirectResponse(url=authorize_url, status_code=status.HTTP_302_FOUND)
        response.set_cookie(
            key=OAUTH_STATE_COOKIE_NAME,
            value=signed_state,
            max_age=OAUTH_STATE_TTL_SECONDS,
            httponly=True,
            secure=is_secure_request(request, cfg.public_base_url),
            samesite="lax",
            path="/",
        )
        return response

    @app.get("/auth/google/callback", name="auth_google_callback")
    async def auth_google_callback(
        request: Request,
        code: str | None = Query(default=None),
        state: str | None = Query(default=None),
        error: str | None = Query(default=None),
    ) -> Response:
        if not cfg.google_oauth_enabled:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Google Sign-In is not configured.",
            )
        if error:
            qs = urlencode({"error": f"Google sign-in canceled or failed ({error})."})
            return RedirectResponse(url=f"/login?{qs}", status_code=status.HTTP_302_FOUND)

        raw_state_cookie = request.cookies.get(OAUTH_STATE_COOKIE_NAME, "")
        state_payload = verify_payload(raw_state_cookie, cfg.session_secret)
        expected_state = str(state_payload.get("state") or "") if state_payload else ""
        if (
            not code
            or not state
            or not expected_state
            or not secrets.compare_digest(state, expected_state)
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired OAuth state. Please try signing in again.",
            )

        safe_next = sanitize_next_path(
            str(state_payload.get("next") or "/") if state_payload else "/"
        )
        redirect_uri = build_google_redirect_uri(request, cfg.public_base_url)

        try:
            userinfo = await oauth_client.exchange_code_for_userinfo(
                code=code,
                redirect_uri=redirect_uri,
                client_id=cfg.google_client_id,
                client_secret=cfg.google_client_secret,
            )
        except GoogleOAuthError as exc:
            configure_redacted_logging().warning("Google OAuth exchange failed.")
            qs = urlencode({"error": str(exc)})
            resp = RedirectResponse(url=f"/login?{qs}", status_code=status.HTTP_302_FOUND)
            resp.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
            return resp

        if not userinfo.email_verified or userinfo.email.lower() not in cfg.allowed_emails:
            denied = HTMLResponse(
                render_forbidden_html(email=userinfo.email),
                status_code=status.HTTP_403_FORBIDDEN,
            )
            denied.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
            denied.delete_cookie(SESSION_COOKIE_NAME, path="/")
            return denied

        signed_session = sign_payload(
            {"email": userinfo.email.lower()},
            cfg.session_secret,
            ttl_seconds=SESSION_TTL_SECONDS,
        )
        response = RedirectResponse(url=safe_next, status_code=status.HTTP_302_FOUND)
        response.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=signed_session,
            max_age=SESSION_TTL_SECONDS,
            httponly=True,
            secure=is_secure_request(request, cfg.public_base_url),
            samesite="lax",
            path="/",
        )
        return response

    @app.api_route("/logout", methods=["POST", "GET"])
    def logout() -> RedirectResponse:
        response = RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
        response.delete_cookie(SESSION_COOKIE_NAME, path="/")
        response.delete_cookie(OAUTH_STATE_COOKIE_NAME, path="/")
        return response

    @app.get("/api/health")
    def get_health() -> dict[str, Any]:
        return dataclasses.asdict(coordinator.health_snapshot())

    @app.get("/api/reports/{date_str}", dependencies=[Depends(verify_api_auth)])
    def get_report_json(date_str: str) -> dict[str, Any]:
        events = store.list_events_for_local_date(date_str, timezone_name=cfg.timezone_name)
        report = build_daily_report(events, date_str=date_str, timezone_name=cfg.timezone_name)
        return dataclasses.asdict(report)

    @app.get(
        "/reports/{date_str}.md",
        response_class=PlainTextResponse,
        dependencies=[Depends(verify_api_auth)],
    )
    def get_report_markdown(date_str: str) -> str:
        events = store.list_events_for_local_date(date_str, timezone_name=cfg.timezone_name)
        report = build_daily_report(events, date_str=date_str, timezone_name=cfg.timezone_name)
        write_daily_report_file(report, cfg.reports_dir)
        return report.markdown

    @app.get("/reports/{date_str}", response_class=HTMLResponse)
    def get_report_html(
        date_str: str,
        signed_in_email: str | None = Depends(verify_web_auth),  # noqa: B008
    ) -> str:
        events = store.list_events_for_local_date(date_str, timezone_name=cfg.timezone_name)
        report = build_daily_report(events, date_str=date_str, timezone_name=cfg.timezone_name)
        dates = store.list_available_dates(
            timezone_name=cfg.timezone_name,
            exclude_null_reasons=HIDDEN_DASHBOARD_NULL_REASONS,
        ) or [date_str]
        health = dataclasses.asdict(coordinator.health_snapshot())
        return _render_dashboard_html(
            report,
            dates,
            health,
            signed_in_email=signed_in_email,
        )

    @app.get("/", response_class=HTMLResponse)
    def get_index(
        signed_in_email: str | None = Depends(verify_web_auth),  # noqa: B008
    ) -> str:
        dates = store.list_available_dates(
            timezone_name=cfg.timezone_name,
            exclude_null_reasons=HIDDEN_DASHBOARD_NULL_REASONS,
        )
        latest = (
            dates[0]
            if dates
            else datetime.now(tz=ZoneInfo(cfg.timezone_name)).strftime("%Y-%m-%d")
        )
        events = store.list_events_for_local_date(latest, timezone_name=cfg.timezone_name)
        report = build_daily_report(events, date_str=latest, timezone_name=cfg.timezone_name)
        health = dataclasses.asdict(coordinator.health_snapshot())
        return _render_dashboard_html(
            report,
            dates or [latest],
            health,
            signed_in_email=signed_in_email,
        )

    return app
