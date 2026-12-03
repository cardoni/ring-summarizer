"""Fernet-encrypted rotating refresh-token store (§3.1 & §5.6)."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class TokenStoreError(RuntimeError):
    """Raised when the encrypted token store cannot be unlocked or read."""


@dataclass(frozen=True, slots=True)
class StoredTokenMetadata:
    updated_at: str
    rotation_count: int


class EncryptedTokenStore:
    """Atomic Fernet-encrypted persistence for Ring's rotating refresh token."""

    def __init__(self, token_path: Path, encryption_key: str) -> None:
        if not encryption_key or not encryption_key.strip():
            raise TokenStoreError(
                "RING_TOKEN_ENCRYPTION_KEY is required to encrypt Ring refresh tokens at rest."
            )
        self._path = token_path
        try:
            self._fernet = Fernet(encryption_key.strip().encode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise TokenStoreError(
                "Invalid RING_TOKEN_ENCRYPTION_KEY; expected 32-byte URL-safe base64 Fernet key."
            ) from exc

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.is_file()

    def load_token(self) -> str | None:
        if not self._path.is_file():
            return None
        ciphertext = self._path.read_bytes()
        try:
            plaintext = self._fernet.decrypt(ciphertext)
        except InvalidToken as exc:
            raise TokenStoreError(
                "Failed to decrypt ring_token.enc with configured RING_TOKEN_ENCRYPTION_KEY."
            ) from exc
        payload = json.loads(plaintext.decode("utf-8"))
        token = payload.get("refresh_token")
        return str(token) if isinstance(token, str) and token else None

    def load_metadata(self) -> StoredTokenMetadata | None:
        if not self._path.is_file():
            return None
        ciphertext = self._path.read_bytes()
        plaintext = self._fernet.decrypt(ciphertext)
        payload = json.loads(plaintext.decode("utf-8"))
        return StoredTokenMetadata(
            updated_at=str(payload.get("updated_at", "")),
            rotation_count=int(payload.get("rotation_count", 0)),
        )

    def save_token(self, refresh_token: str, *, is_rotation: bool = True) -> StoredTokenMetadata:
        cleaned = refresh_token.strip()
        if not cleaned:
            raise ValueError("Refusing to persist an empty refresh token.")

        prior = self.load_metadata() if self.exists() else None
        rotations = (prior.rotation_count + 1) if (prior and is_rotation) else (
            prior.rotation_count if prior else 0
        )
        now_iso = datetime.now(tz=UTC).isoformat()
        cleartext_bytes = json.dumps(
            {
                "refresh_token": cleaned,
                "updated_at": now_iso,
                "rotation_count": rotations,
            }
        ).encode("utf-8")
        encrypted = self._fernet.encrypt(cleartext_bytes)

        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ring_token_", suffix=".tmp", dir=str(self._path.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            os.chmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(encrypted)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self._path)
            os.chmod(self._path, 0o600)
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

        return StoredTokenMetadata(updated_at=now_iso, rotation_count=rotations)

    def on_refresh_token_updated(self, new_refresh_token: str) -> None:
        self.save_token(new_refresh_token, is_rotation=True)
