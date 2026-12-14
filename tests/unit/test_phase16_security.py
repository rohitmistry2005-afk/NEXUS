from __future__ import annotations

import pytest
from backend.app.core.auth import (
    ApiKeyVerifier,
    determine_required_scope,
    hash_api_token,
    is_scope_sufficient,
)
from backend.app.core.config import Settings
from backend.app.core.exceptions import (
    ConfigurationError,
    InvalidDocumentFormatError,
    UnsafeStoragePathError,
    UnsupportedDocumentTypeError,
)
from backend.app.core.privacy import sanitize_secret_text
from backend.app.core.rate_limiter import SlidingWindowRateLimiter
from backend.app.core.security import validate_upload_filename_safety
from backend.app.ingestion.validator import DocumentValidator


def test_api_key_verifier_hashed_keys_and_no_plaintext_leak() -> None:
    admin_secret = "nexus-super-admin-secret-991"
    reader_secret = "nexus-read-only-secret-220"
    prehashed_writer = hash_api_token("nexus-writer-secret-550")

    verifier = ApiKeyVerifier(
        [
            f"admin:{admin_secret}",
            f"reader:{reader_secret}",
            f"writer:sha256:{prehashed_writer}",
        ]
    )
    assert verifier.key_count == 3

    # Verify plaintext tokens are NOT retained inside key records
    for key_entry in verifier._keys:
        assert admin_secret not in str(key_entry)
        assert reader_secret not in str(key_entry)
        assert len(key_entry.sha256_digest) == 64

    p_admin = verifier.verify_token(admin_secret)
    assert p_admin is not None and p_admin.role == "admin"

    p_reader = verifier.verify_token(reader_secret)
    assert p_reader is not None and p_reader.role == "reader"

    p_writer = verifier.verify_token("nexus-writer-secret-550")
    assert p_writer is not None and p_writer.role == "writer"

    assert verifier.verify_token("wrong-secret") is None
    assert verifier.verify_token(None) is None

    # Scope mapping checks
    assert determine_required_scope("DELETE", "/api/v1/sources/123") == "admin"
    assert determine_required_scope("POST", "/api/v1/vectors/reconcile") == "admin"
    assert determine_required_scope("POST", "/api/v1/sources/upload") == "writer"
    assert determine_required_scope("POST", "/api/v1/search/hybrid") == "reader"
    assert determine_required_scope("GET", "/api/v1/knowledge-bases") == "reader"

    assert is_scope_sufficient(actor_role="reader", required_scope="reader") is True
    assert is_scope_sufficient(actor_role="reader", required_scope="writer") is False
    assert is_scope_sufficient(actor_role="reader", required_scope="admin") is False
    assert is_scope_sufficient(actor_role="admin", required_scope="admin") is True


def test_sliding_window_rate_limiter_deterministic_reset() -> None:
    now = [1000.0]
    limiter = SlidingWindowRateLimiter(
        read_limit=3,
        heavy_limit=2,
        window_seconds=60,
        clock=lambda: now[0],
    )

    # Read tier permits 3 within window, blocks 4th
    assert limiter.check("ip:1", method="GET", path="/api/v1/knowledge-bases").allowed is True
    assert limiter.check("ip:1", method="GET", path="/api/v1/knowledge-bases").allowed is True
    d3 = limiter.check("ip:1", method="GET", path="/api/v1/knowledge-bases")
    assert d3.allowed is True and d3.remaining == 0

    d4 = limiter.check("ip:1", method="GET", path="/api/v1/knowledge-bases")
    assert d4.allowed is False and d4.retry_after_seconds == 60

    # Heavy tier has independent limit=2
    h1 = limiter.check("ip:1", method="POST", path="/api/v1/chat")
    h2 = limiter.check("ip:1", method="POST", path="/api/v1/search/hybrid")
    h3 = limiter.check("ip:1", method="POST", path="/api/v1/reasoning/verify")
    assert h1.allowed and h2.allowed and h2.tier == "heavy"
    assert h3.allowed is False

    # Advance past window -> resets cleanly
    now[0] += 61.0
    after_reset = limiter.check("ip:1", method="GET", path="/api/v1/knowledge-bases")
    assert after_reset.allowed is True and after_reset.remaining == 2


def test_cors_wildcard_rejected_when_auth_enabled(isolated_settings: Settings) -> None:
    with pytest.raises(ConfigurationError):
        isolated_settings.model_copy(deep=True)
        Settings(
            project_root=isolated_settings.project_root,
            auth_enabled=True,
            cors_origins=["*"],
        )


def test_upload_validator_and_filename_safety_rejects_malicious_inputs(
    isolated_settings: Settings, tmp_path
) -> None:
    for unsafe_name in (
        "../secret.txt",
        "..\\..\\boot.ini",
        "dir/file.txt",
        "C:\\Windows\\System32\\a.pdf",
        "\\\\server\\share\\file.pdf",
        "bad\x00file.txt",
        "CON.txt",
        "file.txt.",
        "notes.pdf:zone.identifier",
    ):
        with pytest.raises(UnsafeStoragePathError):
            validate_upload_filename_safety(unsafe_name)

    strict_settings = isolated_settings.model_copy(
        update={"strict_upload_filename_validation": True}
    )
    validator = DocumentValidator(strict_settings)
    with pytest.raises(UnsafeStoragePathError):
        validator.check_extension("../../evil.pdf")

    spoof_pdf = tmp_path / "spoof.pdf"
    spoof_pdf.write_bytes(b"MZ\x90\x00NOT_A_REAL_PDF" + b"\x00" * 64)
    with pytest.raises(InvalidDocumentFormatError):
        validator.validate_file(spoof_pdf, original_filename="spoof.pdf")

    exe_ext = tmp_path / "payload.exe"
    exe_ext.write_bytes(b"MZ\x90\x00")
    with pytest.raises(UnsupportedDocumentTypeError):
        validator.validate_file(exe_ext, original_filename="payload.exe")

    redacted = sanitize_secret_text(
        "Authorization: Bearer secret-token-value-123 AIzaSyDummyKeyValue1234567890"
    )
    assert "secret-token-value-123" not in redacted
    assert "AIzaSyDummyKeyValue1234567890" not in redacted
