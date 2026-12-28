"""Secret-safe Git source URL validation and cached checkout primitives.

Repository credentials and trust anchors are process/deployment inputs. They
are deliberately absent from the MCP tool schema: callers provide only a
non-secret clone URL and an optional branch, tag, or full commit id.
"""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

__all__ = [
    "GitSourceError",
    "classify_git_error",
    "materialize_repository",
    "normalize_git_clone_url",
    "normalize_git_ref",
    "redact_git_source_text",
]

_FULL_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_RESOLVED_COMMIT_RE = re.compile(r"^[0-9a-fA-F]{40,64}$")
_SCP_LIKE_RE = re.compile(
    r"^(?P<user>[A-Za-z0-9._-]+)@(?P<host>\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+):(?P<path>[^\s]+)$",
)
_URL_USERINFO_RE = re.compile(
    r"(?P<prefix>\b(?:https?|ssh|git|file)://)(?P<userinfo>[^\s@]+)@",
    re.IGNORECASE,
)
_SCP_CREDENTIAL_RE = re.compile(
    r"(?<![A-Za-z0-9._-])(?P<user>[A-Za-z0-9._-]+):(?P<secret>[^\s@]+)@"
    r"(?P<host>\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.-]+):",
)
_SENSITIVE_QUERY_RE = re.compile(
    r"(?P<prefix>[?&](?:access_token|auth|client_secret|code|id_token|password|"
    r"private_token|refresh_token|token)=)(?P<secret>[^\s&#]+)",
    re.IGNORECASE,
)
_AUTHORIZATION_RE = re.compile(
    r"(?P<prefix>\b(?:authorization\s*[:=]\s*(?:basic|bearer)\s+|bearer\s+))(?P<secret>[^\s,;]+)",
    re.IGNORECASE,
)
_TLS_ERROR_MARKERS = (
    "ssl certificate problem",
    "server certificate verification failed",
    "unable to get local issuer certificate",
    "unable to get issuer certificate",
    "self-signed certificate in certificate chain",
    "self signed certificate in certificate chain",
    "certificate verify failed",
    "unknown ca",
    "untrusted root",
    "issuer certificate",
    "cafile: none",
)
_AUTH_ERROR_MARKERS = (
    "authentication failed",
    "invalid username or password",
    "permission denied (publickey",
    "permission denied, please try again",
    "http basic auth failed",
    "401 unauthorized",
    "403 forbidden",
    "could not read username",
    "could not read password",
)
_REF_ERROR_MARKERS = (
    "couldn't find remote ref",
    "could not find remote ref",
    "remote ref does not exist",
    "not our ref",
    "server does not allow request for unadvertised object",
    "unadvertised object",
    "no such ref was fetched",
    "no such remote ref",
    "couldn't find any revision to fetch",
    "could not find any revision to fetch",
    "reference is not a tree",
    "could not parse object",
    "not a valid object name",
)
_NETWORK_ERROR_MARKERS = (
    "couldn't resolve host",
    "could not resolve host",
    "failed to connect",
    "connection refused",
    "connection timed out",
    "network is unreachable",
    "network unreachable",
    "temporary failure in name resolution",
    "connection reset by peer",
    "proxyconnect",
    "proxy connection",
)


class GitSourceError(ValueError):
    """A safe, typed source-ingestion error suitable for an MCP response."""

    def __init__(self, error_kind: str, message: str) -> None:
        super().__init__(message)
        self.error_kind = error_kind

    def envelope(self) -> dict[str, Any]:
        return {
            "status": "error",
            "error_kind": self.error_kind,
            "error": str(self),
        }


def redact_git_source_text(text: str) -> str:
    """Remove legacy URL credentials and auth material from arbitrary Git text."""
    redacted = _URL_USERINFO_RE.sub(r"\g<prefix>[REDACTED]@", str(text))
    redacted = _SCP_CREDENTIAL_RE.sub(r"[REDACTED]@\g<host>:", redacted)
    redacted = _SENSITIVE_QUERY_RE.sub(r"\g<prefix>[REDACTED]", redacted)
    return _AUTHORIZATION_RE.sub(r"\g<prefix>[REDACTED]", redacted)


def _url_error(message: str) -> GitSourceError:
    return GitSourceError("url_form_invalid", message)


def _normalized_netloc(parsed: Any, *, scheme: str) -> str:
    try:
        host = parsed.hostname
        port = parsed.port
    except ValueError as exc:
        raise _url_error("Repository URL has an invalid host or port.") from exc
    if not host:
        raise _url_error("Repository URL must include a host.")

    # SSH may carry a non-secret login such as git@. HTTPS credentials must
    # come from the server-side helper/askpass configuration instead.
    if parsed.password is not None or (scheme in {"http", "https"} and parsed.username is not None):
        raise GitSourceError(
            "credential_in_url",
            "Repository URLs must not contain userinfo; configure the server-side Git credential store or askpass.",
        )

    host_text = f"[{host}]" if ":" in host and not host.startswith("[") else host
    default_port = (scheme == "https" and port == 443) or (scheme == "http" and port == 80)
    port_text = "" if port is None or default_port else f":{port}"
    user_text = ""
    if parsed.username is not None:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", parsed.username):
            raise _url_error("Repository URL contains an invalid SSH login.")
        user_text = f"{parsed.username}@"
    return f"{user_text}{host_text.lower()}{port_text}"


def _reject_browse_path(host: str, path: str) -> None:
    segments = [unquote(part) for part in path.split("/") if part]
    lowered = [part.lower() for part in segments]
    host = host.lower().rstrip(".")

    if host in {"raw.githubusercontent.com", "gist.github.com"}:
        raise _url_error("A repository clone URL is required, not a raw or gist browse URL.")
    if host in {"github.com", "www.github.com"} and len(lowered) > 2:
        if lowered[2] in {
            "archive",
            "blob",
            "blame",
            "commit",
            "commits",
            "compare",
            "issues",
            "pull",
            "pulls",
            "raw",
            "releases",
            "tree",
        }:
            raise _url_error(
                "GitHub browse URLs are not cloneable; use https://github.com/<owner>/<repository>.git.",
            )

    # GitLab supports nested groups, so the '/-/' delimiter, rather than a
    # fixed path position, separates the project from a browse action.
    for index, segment in enumerate(lowered[:-1]):
        if segment == "-" and lowered[index + 1] in {
            "archive",
            "blob",
            "blame",
            "commits",
            "compare",
            "raw",
            "tags",
            "tree",
        }:
            raise _url_error(
                "GitLab browse URLs are not cloneable; use the repository URL ending in .git.",
            )

    # Bitbucket Server browse form: /projects/<project>/repos/<repo>[/browse].
    # Its smart-HTTP clone form is /scm/<project>/<repo>.git.
    if len(lowered) >= 4 and lowered[0] == "projects" and lowered[2] == "repos":
        raise _url_error(
            "Bitbucket browse URLs are not cloneable; use /scm/<project>/<repository>.git.",
        )
    if lowered and lowered[-1] == "browse":
        raise _url_error("A repository clone URL is required, not a /browse URL.")


def normalize_git_clone_url(repo_url: str) -> str:
    """Validate and canonicalize a clone URL without retaining credentials.

    HTTPS, SSH, scp-like Git URLs, and local paths are accepted. Known web
    browse forms are rejected before a Git subprocess can follow an anonymous
    login redirect and misreport the problem as authentication.
    """
    if not isinstance(repo_url, str) or not repo_url.strip():
        raise _url_error("repo_url is required.")
    value = repo_url.strip()
    if any(char.isspace() or ord(char) < 32 for char in value) or value.startswith("-"):
        raise _url_error("Repository URL must not contain whitespace, control characters, or option syntax.")

    scp_match = _SCP_LIKE_RE.fullmatch(value)
    if scp_match:
        path = scp_match.group("path").rstrip("/")
        if not path or path.endswith("/browse") or "/-/" in path:
            raise _url_error("A repository clone path is required, not a browse path.")
        return f"{scp_match.group('user')}@{scp_match.group('host').lower()}:{path}"

    if "://" not in value:
        if "@" in value and ":" in value.split("@", 1)[0]:
            raise GitSourceError(
                "credential_in_url",
                "Repository URLs must not contain credentials; use a server-side credential source.",
            )
        # Existing local-path passthrough remains available for development
        # and for source materialized on the shared source volume.
        return value

    try:
        parsed = urlsplit(value)
    except ValueError as exc:
        raise _url_error("Repository URL is malformed.") from exc
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "ssh", "git", "file"}:
        raise _url_error("Repository URL scheme must be HTTPS, SSH, Git, or file.")
    if parsed.query or parsed.fragment:
        raise _url_error("Repository URL must not contain a query string or fragment; use the plain clone URL.")

    if scheme == "file":
        if parsed.netloc or not parsed.path:
            raise _url_error("file repository URLs must name a local absolute path.")
        return urlunsplit(("file", "", parsed.path.rstrip("/"), "", ""))

    netloc = _normalized_netloc(parsed, scheme=scheme)
    path = parsed.path.rstrip("/")
    if not path or path == "/":
        raise _url_error("Repository URL must include a repository path.")
    _reject_browse_path(str(parsed.hostname), path)
    return urlunsplit((scheme, netloc, path, "", ""))


def normalize_git_ref(ref: str | None) -> str | None:
    """Return a safe branch/tag/40-hex commit argument, or None for HEAD."""
    if ref is None:
        return None
    value = str(ref).strip()
    if not value:
        return None
    if len(value) > 1024 or value.startswith("-") or any(
        char.isspace() or ord(char) < 32 for char in value
    ):
        raise GitSourceError(
            "ref_invalid",
            "Git ref must be a branch, tag, or full 40-hex commit id without whitespace or option syntax.",
        )
    if _FULL_COMMIT_RE.fullmatch(value):
        return value.lower()
    if value != "HEAD":
        segments = value.split("/")
        if (
            any(marker in value for marker in ("..", "@{", "//"))
            or any(char in value for char in ":~^\\*?[")
            or value.startswith("/")
            or value.endswith(("/", "."))
            or any(not segment or segment.startswith(".") or segment.endswith(".lock") for segment in segments)
        ):
            raise GitSourceError(
                "ref_invalid",
                "Git ref must be a branch, tag, or full 40-hex commit id, not a refspec or revision expression.",
            )
    return value


def classify_git_error(
    stderr: str,
    *,
    operation: str = "git",
    requested_ref: str | None = None,
) -> str:
    """Classify Git stderr without exposing the original process output."""
    lowered = redact_git_source_text(stderr).lower()
    if any(marker in lowered for marker in _TLS_ERROR_MARKERS):
        return "tls_ca_untrusted"
    if any(marker in lowered for marker in _AUTH_ERROR_MARKERS):
        return "authentication_failed"
    if operation == "fetch":
        if any(marker in lowered for marker in _REF_ERROR_MARKERS):
            return "ref_unavailable"
        # Upload-pack implementations differ in how they report a rejected
        # raw object id. Once TLS/auth/transport causes are excluded, a failed
        # full-commit fetch is an unavailable-or-forbidden object, not a
        # generic authentication or index failure.
        if (
            requested_ref is not None
            and _FULL_COMMIT_RE.fullmatch(requested_ref)
            and not any(marker in lowered for marker in _NETWORK_ERROR_MARKERS)
        ):
            return "ref_unavailable"
    return "git_failed"


def _fixed_git_config() -> list[str]:
    """Build non-secret per-command config from deployment-owned inputs."""
    args = ["-c", "credential.useHttpPath=false"]
    credential_file = (os.environ.get("AUDIT_MCP_GIT_CREDENTIAL_FILE") or "").strip()
    if credential_file:
        path = Path(credential_file).expanduser()
        if not path.is_file():
            raise GitSourceError(
                "credential_source_unavailable",
                "Configured Git credential store is missing or is not a regular file.",
            )
        helper = f"store --file={shlex.quote(str(path))}"
        # Reset inherited helpers before selecting the fixed deployment store.
        args.extend(["-c", "credential.helper=", "-c", f"credential.helper={helper}"])

    ca_file = (os.environ.get("AUDIT_MCP_GIT_CA_FILE") or "").strip()
    if ca_file:
        path = Path(ca_file).expanduser()
        if not path.is_file():
            raise GitSourceError(
                "ca_bundle_unavailable",
                "Configured Git CA bundle is missing or is not a regular file.",
            )
        args.extend(["-c", f"http.sslCAInfo={path}"])
    return args


def _git_environment() -> dict[str, str]:
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    askpass = (os.environ.get("AUDIT_MCP_GIT_ASKPASS") or "").strip()
    if askpass:
        env["GIT_ASKPASS"] = askpass
    return env


def _decode_process_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _run_git(
    args: list[str],
    *,
    timeout_seconds: int,
    operation: str = "git",
    requested_ref: str | None = None,
) -> subprocess.CompletedProcess[str]:
    argv = ["git", *_fixed_git_config(), *args]
    try:
        return subprocess.run(  # noqa: S603 -- fixed executable, validated non-secret arguments
            argv,
            capture_output=True,
            check=True,
            timeout=timeout_seconds,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_git_environment(),
        )
    except subprocess.CalledProcessError as exc:
        process_output = "\n".join(
            part
            for part in (
                _decode_process_text(exc.stderr),
                _decode_process_text(exc.stdout),
            )
            if part
        )
        stderr = redact_git_source_text(process_output).strip()
        kind = classify_git_error(
            stderr,
            operation=operation,
            requested_ref=requested_ref,
        )
        detail = stderr[:1200]
        if kind == "tls_ca_untrusted":
            message = (
                "Git could not verify the repository TLS certificate. Import the issuing/root CA through "
                "AUDIT_MCP_ENTERPRISE_CA_DIR or set AUDIT_MCP_GIT_CA_FILE, then restart audit-mcp."
            )
        elif kind == "ref_unavailable":
            message = (
                "The requested Git ref is unavailable. Use an advertised branch/tag or a reachable full "
                "40-hex commit id; the server may forbid fetching arbitrary commits."
            )
        elif kind == "authentication_failed":
            message = "Git authentication failed; check the deployment-owned per-host credential source."
        else:
            message = f"Git {operation} failed (exit {exc.returncode})."
        if detail:
            message = f"{message} Git: {detail}"
        raise GitSourceError(kind, message) from None
    except subprocess.TimeoutExpired:
        raise GitSourceError("git_timeout", f"Git {operation} timed out after {timeout_seconds}s.") from None
    except OSError:
        raise GitSourceError("git_unavailable", "Git could not be executed on the audit-mcp server.") from None


def _advertised_ref_for_commit(
    destination: Path,
    commit: str,
    *,
    timeout_seconds: int,
) -> str | None:
    """Find a fetchable advertised ref for servers rejecting direct SHA wants."""
    output = _run_git(
        ["-C", str(destination), "ls-remote", "origin"],
        timeout_seconds=timeout_seconds,
        operation="ref discovery",
    ).stdout
    candidates: list[tuple[int, str]] = []
    for line in output.splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) != 2:
            continue
        object_id, ref = fields
        if object_id.lower() != commit.lower():
            continue
        peeled = ref.endswith("^{}")
        if peeled:
            ref = ref[:-3]
        if ref == "HEAD":
            priority = 0
        elif ref.startswith("refs/heads/"):
            priority = 1
        elif ref.startswith("refs/tags/"):
            priority = 2
        else:
            continue
        candidates.append((priority, ref))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][1]


def materialize_repository(
    repo_url: str,
    ref: str | None,
    destination: Path,
    *,
    timeout_seconds: int,
) -> dict[str, Any]:
    """Fetch and detach one requested ref using identical fresh/cache paths."""
    normalized_url = normalize_git_clone_url(repo_url)
    requested_ref = normalize_git_ref(ref)
    if not shutil.which("git"):
        raise GitSourceError("git_unavailable", "Git is not installed on the audit-mcp server.")

    cached = (destination / ".git").exists()
    if destination.exists() and not cached:
        raise GitSourceError("cache_invalid", "The Git cache destination exists but is not a Git checkout.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fetch_target = requested_ref or "HEAD"

    try:
        if cached:
            # Replace any legacy credential-bearing origin before fetch. The
            # normalized URL is non-secret and credentials now come only from
            # the fixed helper/askpass configuration.
            _run_git(
                ["-C", str(destination), "remote", "set-url", "origin", normalized_url],
                timeout_seconds=timeout_seconds,
                operation="remote configuration",
            )
        else:
            _run_git(["init", "--quiet", str(destination)], timeout_seconds=timeout_seconds, operation="init")
            _run_git(
                ["-C", str(destination), "remote", "add", "origin", normalized_url],
                timeout_seconds=timeout_seconds,
                operation="remote configuration",
            )

        # This exact path handles branch names, tags, HEAD, and full 40-hex
        # commit ids for both a fresh checkout and a cached re-fetch.
        requested_commit = (
            requested_ref.lower()
            if requested_ref is not None and _FULL_COMMIT_RE.fullmatch(requested_ref)
            else None
        )
        try:
            _run_git(
                [
                    "-C", str(destination), "fetch", "--depth", "1", "--no-tags",
                    "origin", fetch_target,
                ],
                timeout_seconds=timeout_seconds,
                operation="fetch",
                requested_ref=requested_ref,
            )
        except GitSourceError as exc:
            if requested_commit is None or exc.error_kind != "ref_unavailable":
                raise
            # Some upload-pack implementations reject a raw SHA even when it
            # is an advertised branch/tag tip. Fall back to that exact ref;
            # the post-checkout equality check below prevents any substitution.
            advertised_ref = _advertised_ref_for_commit(
                destination,
                requested_commit,
                timeout_seconds=timeout_seconds,
            )
            if advertised_ref is None:
                raise
            _run_git(
                [
                    "-C", str(destination), "fetch", "--depth", "1", "--no-tags",
                    "origin", advertised_ref,
                ],
                timeout_seconds=timeout_seconds,
                operation="fetch",
                requested_ref=requested_ref,
            )
        _run_git(
            ["-C", str(destination), "checkout", "--detach", "--force", "FETCH_HEAD"],
            timeout_seconds=timeout_seconds,
            operation="checkout",
        )
        resolved = _run_git(
            ["-C", str(destination), "rev-parse", "--verify", "HEAD^{commit}"],
            timeout_seconds=timeout_seconds,
            operation="revision resolution",
        ).stdout.strip()
    except GitSourceError:
        if not cached:
            shutil.rmtree(destination, ignore_errors=True)
        raise

    if requested_commit is not None and resolved.lower() != requested_commit:
        if not cached:
            shutil.rmtree(destination, ignore_errors=True)
        raise GitSourceError(
            "ref_unavailable",
            "The fetched object did not resolve to the requested full commit id.",
        )
    if not _RESOLVED_COMMIT_RE.fullmatch(resolved):
        if not cached:
            shutil.rmtree(destination, ignore_errors=True)
        raise GitSourceError("git_failed", "Git returned an invalid resolved commit id.")
    return {
        "status": "ready",
        "path": str(destination),
        "repo_url": normalized_url,
        "ref": requested_ref or "HEAD",
        "resolved_ref": resolved,
        "cached": cached,
    }
