"""Authentication & Signed Session Cookie Manager for Admin Portal (Web 2)."""

from __future__ import annotations

import hashlib
import hmac
from http.cookies import SimpleCookie
import os
import secrets
import time


DEFAULT_ADMIN_USERNAME = "admin"
DEFAULT_ADMIN_PASSWORD = "HardwareRAG@2026"
SESSION_TTL_SECONDS = 12 * 3600
COOKIE_NAME = "vnhw_admin_session"


class AdminAuthManager:
    """PBKDF2 password verification + HMAC-SHA256 stateless session tokens."""

    def __init__(
        self,
        username: str | None = None,
        password: str | None = None,
        secret: str | None = None,
        ttl_seconds: int = SESSION_TTL_SECONDS,
    ) -> None:
        self.username = str(
            username if username is not None else os.environ.get("ADMIN_USERNAME", DEFAULT_ADMIN_USERNAME)
        )
        raw_password = str(
            password if password is not None else os.environ.get("ADMIN_PASSWORD", DEFAULT_ADMIN_PASSWORD)
        )
        self._salt = secrets.token_bytes(16)
        self._pw_hash = self._hash_password(raw_password, self._salt)
        secret_str = str(
            secret if secret is not None else os.environ.get("ADMIN_SESSION_SECRET", "")
        )
        self._secret = secret_str.encode("utf-8") if secret_str else secrets.token_bytes(32)
        self.ttl_seconds = int(ttl_seconds)
        self._revoked_sigs: set[str] = set()

    @staticmethod
    def _hash_password(password: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, 120_000)

    def authenticate_detailed(self, username: str, password: str) -> tuple[bool, str | None, str | None]:
        """Verifies credentials and returns `(ok, error_code, vietnamese_message)`."""
        clean_user = (username or "").strip()
        raw_pw = password or ""
        if not clean_user:
            return False, "EMPTY_USERNAME", "Vui lòng nhập tên tài khoản."
        if not raw_pw:
            return False, "EMPTY_PASSWORD", "Vui lòng nhập mật khẩu."
        if not hmac.compare_digest(clean_user, self.username):
            return False, "USER_NOT_FOUND", "Tài khoản không tồn tại trong hệ thống quản trị."
        cand_hash = self._hash_password(raw_pw, self._salt)
        if not hmac.compare_digest(cand_hash, self._pw_hash):
            return False, "INVALID_PASSWORD", "Mật khẩu không chính xác. Vui lòng kiểm tra và thử lại."
        return True, None, None

    def verify_credentials(self, username: str, password: str) -> bool:
        """Checks submitted username/password using constant-time comparison."""
        ok, _, _ = self.authenticate_detailed(username, password)
        return ok

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def create_session_token(self, username: str | None = None) -> str:
        """Creates signed token `<username>|<exp_ts>|<hmac_sig>`."""
        user = username or self.username
        exp_ts = int(time.time()) + self.ttl_seconds
        payload = f"{user}|{exp_ts}"
        sig = self._sign(payload)
        return f"{payload}|{sig}"

    def extract_token_from_cookie(self, cookie_header: str | None) -> str | None:
        if not cookie_header:
            return None
        cookie = SimpleCookie()
        try:
            cookie.load(cookie_header)
        except Exception:
            return None
        morsel = cookie.get(COOKIE_NAME)
        return morsel.value if morsel is not None else None

    def verify_token(self, token: str | None) -> str | None:
        """Returns authenticated username if token signature and expiry are valid."""
        if not token:
            return None
        parts = token.split("|")
        if len(parts) != 3:
            return None
        user, exp_str, sig = parts
        if sig in self._revoked_sigs:
            return None
        try:
            exp_ts = int(exp_str)
        except ValueError:
            return None
        if exp_ts < int(time.time()):
            return None
        expected_sig = self._sign(f"{user}|{exp_str}")
        if not hmac.compare_digest(sig, expected_sig):
            return None
        if not hmac.compare_digest(user, self.username):
            return None
        return user

    def is_authenticated(self, cookie_header: str | None) -> bool:
        return self.get_authenticated_user(cookie_header) is not None

    def get_authenticated_user(self, cookie_header: str | None) -> str | None:
        token = self.extract_token_from_cookie(cookie_header)
        return self.verify_token(token)

    def revoke_cookie(self, cookie_header: str | None) -> None:
        token = self.extract_token_from_cookie(cookie_header)
        if token:
            parts = token.split("|")
            if len(parts) == 3:
                self._revoked_sigs.add(parts[2])

    def build_set_cookie_header(self, token: str) -> str:
        return f"{COOKIE_NAME}={token}; HttpOnly; SameSite=Lax; Path=/; Max-Age={self.ttl_seconds}"

    @staticmethod
    def build_clear_cookie_header() -> str:
        return f"{COOKIE_NAME}=; HttpOnly; SameSite=Lax; Path=/; Max-Age=0"
