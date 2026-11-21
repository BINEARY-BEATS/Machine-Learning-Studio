"""Security utilities: URL credential masking, SHA-256 artifact manifests, safe zip extraction."""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path
from urllib.parse import urlparse, urlunparse

PICKLE_TRUST_WARNING = "Models are Python pickles — only open files you trust."
_CRED_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://[^/:@\s]+):([^@\s]+)@")


def mask_url(url: str) -> str:
    """Mask password credentials in a URL (`user:***@host`) while preserving user, host, path, query."""
    if not url or "://" not in url:
        return url
    masked = _CRED_RE.sub(r"\1:***@", url)
    if masked != url:
        return masked
    try:
        parsed = urlparse(url)
        if parsed.password is not None:
            user = parsed.username or ""
            host = parsed.hostname or ""
            port = f":{parsed.port}" if parsed.port else ""
            netloc = f"{user}:***@{host}{port}"
            return urlunparse((parsed.scheme, netloc, parsed.path, parsed.params, parsed.query, parsed.fragment))
    except Exception:
        pass
    return url


def sha256_file(path: str | Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(65_536):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str | None) -> None:
    """Verify file SHA-256 against manifest digest; raise ValueError on mismatch."""
    if not expected_sha256:
        return
    actual = sha256_file(path)
    if actual.lower() != str(expected_sha256).strip().lower():
        raise ValueError(
            f"Integrity check failed for '{Path(path).name}': SHA-256 mismatch "
            f"(expected {expected_sha256[:12]}…, got {actual[:12]}…)."
        )


def safe_extract_zip(zip_path: str | Path, target_dir: str | Path) -> Path:
    """Extract a zip archive into ``target_dir``, rejecting any member that escapes ``target_dir`` (zip-slip)."""
    dest_root = Path(target_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            if name.startswith(("/", "\\")) or ".." in Path(name).parts:
                raise ValueError(f"Unsafe zip member path rejected (zip-slip): '{name}'")
            resolved = (dest_root / name).resolve()
            if resolved != dest_root and dest_root not in resolved.parents:
                raise ValueError(f"Unsafe zip member path rejected (zip-slip): '{name}'")
        for member in zf.infolist():
            zf.extract(member, dest_root)
    return dest_root
