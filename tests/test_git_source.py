"""Direct-Git protocol, credential-boundary, and enterprise-CA regressions."""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import pytest

from audit_mcp import git_source, server


def _git(cwd: Path, *args: str) -> str:
    env = os.environ.copy()
    env.update({
        "GIT_AUTHOR_NAME": "Audit Test",
        "GIT_AUTHOR_EMAIL": "audit@example.test",
        "GIT_COMMITTER_NAME": "Audit Test",
        "GIT_COMMITTER_EMAIL": "audit@example.test",
    })
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


@pytest.fixture
def source_remote(tmp_path: Path) -> dict[str, object]:
    source = tmp_path / "source"
    source.mkdir()
    _git(source, "init", "--quiet", "--initial-branch=main")
    _git(source, "config", "user.name", "Audit Test")
    _git(source, "config", "user.email", "audit@example.test")
    (source / "tracked.txt").write_text("one\n", encoding="utf-8")
    _git(source, "add", "tracked.txt")
    _git(source, "commit", "--quiet", "-m", "one")
    first = _git(source, "rev-parse", "HEAD")
    _git(source, "tag", "v1.0")
    _git(source, "branch", "feature")

    remote = tmp_path / "remote.git"
    _git(tmp_path, "clone", "--quiet", "--bare", str(source), str(remote))
    _git(source, "remote", "add", "origin", str(remote))
    _git(source, "push", "--quiet", "origin", "main", "feature")
    _git(source, "push", "--quiet", "origin", "v1.0")

    (source / "tracked.txt").write_text("two\n", encoding="utf-8")
    _git(source, "commit", "--quiet", "-am", "two")
    second = _git(source, "rev-parse", "HEAD")
    _git(source, "push", "--quiet", "origin", "main")
    return {
        "source": source,
        "remote": remote,
        "first": first,
        "second": second,
    }


def _wait_clone(repo_url: str, ref: str = "") -> dict[str, object]:
    kickoff = server.clone_repo(repo_url, ref)
    if kickoff.get("status") == "error":
        return kickoff
    assert kickoff["status"] == "pending"
    assert kickoff["kind"] == "clone_repo"
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        snapshot = server.poll_task(str(kickoff["task_id"]))
        if snapshot["status"] in {"completed", "error"}:
            assert snapshot["status"] == "completed", snapshot
            result = snapshot.get("result")
            assert isinstance(result, dict), snapshot
            return result
        time.sleep(0.02)
    raise AssertionError("clone task did not complete")


def test_branch_checkout_returns_exact_resolved_ref(
    source_remote: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    result = _wait_clone(str(source_remote["remote"]), "main")
    assert result["status"] == "ready"
    assert result["ref"] == "main"
    assert result["resolved_ref"] == source_remote["second"]
    assert result["cached"] is False


def test_tag_checkout_uses_same_fetch_path(
    source_remote: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    result = _wait_clone(str(source_remote["remote"]), "v1.0")
    assert result["status"] == "ready"
    assert result["resolved_ref"] == source_remote["first"]


def test_full_40_hex_commit_checkout(
    source_remote: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    result = _wait_clone(str(source_remote["remote"]), str(source_remote["first"]))
    assert result["status"] == "ready", result
    assert result["resolved_ref"] == source_remote["first"]


def test_unavailable_commit_is_typed(
    source_remote: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    result = _wait_clone(str(source_remote["remote"]), "0" * 40)
    assert result["status"] == "error"
    assert result["error_kind"] == "ref_unavailable", result
    assert "branch/tag" in str(result["error"])


def test_cached_ref_re_fetches_and_rechecks_out(
    source_remote: dict[str, object], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    remote = str(source_remote["remote"])
    first = _wait_clone(remote, "main")
    assert first["resolved_ref"] == source_remote["second"]

    source = source_remote["source"]
    assert isinstance(source, Path)
    (source / "tracked.txt").write_text("three\n", encoding="utf-8")
    _git(source, "commit", "--quiet", "-am", "three")
    third = _git(source, "rev-parse", "HEAD")
    _git(source, "push", "--quiet", "origin", "main")

    second = _wait_clone(remote, "main")
    assert second["cached"] is True
    assert second["resolved_ref"] == third
    assert (Path(str(second["path"])) / "tracked.txt").read_text(encoding="utf-8") == "three\n"


@pytest.mark.parametrize(
    "repo_url",
    [
        "https://github.com/acme/widgets/blob/main/src/main.c",
        "https://github.com/acme/widgets/tree/main/src",
        "https://gitlab.example.test/group/widgets/-/tree/main/src",
        "https://gitlab.example.test/group/widgets/-/blob/main/README.md",
        "https://git.example.test/projects/ACME/repos/widgets/browse",
        "https://git.example.test/scm/acme/widgets.git?token=do-not-leak",
    ],
)
def test_browse_and_query_forms_fail_before_subprocess(
    repo_url: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_submit(*args: object, **kwargs: object) -> str:
        raise AssertionError(f"task submitted for browse URL: {args} {kwargs}")

    monkeypatch.setattr(type(server.task_runner), "submit", unexpected_submit)
    result = server.clone_repo(repo_url, "main")
    assert result["status"] == "error"
    assert result["error_kind"] == "url_form_invalid"
    assert "do-not-leak" not in repr(result)


@pytest.mark.parametrize(
    ("repo_url", "expected"),
    [
        ("HTTPS://GitHub.COM/acme/widgets.git/", "https://github.com/acme/widgets.git"),
        ("ssh://git@Git.Example.Test:2222/acme/widgets.git", "ssh://git@git.example.test:2222/acme/widgets.git"),
        ("git@Git.Example.Test:acme/widgets.git", "git@git.example.test:acme/widgets.git"),
        ("ssh://git@git.example.test/acme/widgets.git", "ssh://git@git.example.test/acme/widgets.git"),
    ],
)
def test_valid_clone_urls_are_accepted(repo_url: str, expected: str) -> None:
    assert git_source.normalize_git_clone_url(repo_url) == expected


def test_url_userinfo_is_rejected_without_leaking_or_submitting(monkeypatch: pytest.MonkeyPatch) -> None:
    def unexpected_submit(*args: object, **kwargs: object) -> str:
        raise AssertionError(f"task submitted for credential URL: {args} {kwargs}")

    monkeypatch.setattr(type(server.task_runner), "submit", unexpected_submit)
    result = server.clone_repo("https://alice:supersecret@example.test/acme/widgets.git", "main")
    assert result["status"] == "error"
    assert result["error_kind"] == "credential_in_url"
    assert "supersecret" not in repr(result)
    assert "alice" not in repr(result)


def test_legacy_git_error_is_redacted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    monkeypatch.setattr(git_source.shutil, "which", lambda name: "/usr/bin/git")

    def fail_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(
            128,
            argv,
            stderr=(
                "fatal: https://legacy:legacysecret@example.test/acme/widgets.git "
                "Authorization: Bearer bearersecret"
            ),
        )

    monkeypatch.setattr(git_source.subprocess, "run", fail_run)
    result = server._clone_repo_sync("https://example.test/acme/widgets.git", "main")
    assert result["status"] == "error"
    assert "legacysecret" not in repr(result)
    assert "bearersecret" not in repr(result)
    assert "[REDACTED]" in str(result["error"])


def test_fixed_store_askpass_and_ca_never_enter_secret_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    credentials = tmp_path / "git-credentials"
    credentials.write_text("https://user:storesupersecret@example.test\n", encoding="utf-8")
    ca_bundle = tmp_path / "internal-ca.pem"
    ca_bundle.write_text("test bundle\n", encoding="utf-8")
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    monkeypatch.setenv("AUDIT_MCP_GIT_CREDENTIAL_FILE", str(credentials))
    monkeypatch.setenv("AUDIT_MCP_GIT_CA_FILE", str(ca_bundle))
    monkeypatch.setenv("AUDIT_MCP_GIT_ASKPASS", "/opt/aila/bin/git-askpass")
    monkeypatch.setattr(git_source.shutil, "which", lambda name: "/usr/bin/git")
    calls: list[tuple[list[str], dict[str, object]]] = []

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        stdout = "a" * 40 if "rev-parse" in argv else ""
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(git_source.subprocess, "run", fake_run)
    result = server._clone_repo_sync("https://example.test/acme/widgets.git", "main")
    assert result["status"] == "ready"
    serialized_calls = repr(calls)
    assert "storesupersecret" not in serialized_calls
    assert "storesupersecret" not in repr(result)
    assert any("credential.helper=store --file=" in arg for argv, _ in calls for arg in argv)
    assert any(arg == f"http.sslCAInfo={ca_bundle}" for argv, _ in calls for arg in argv)
    for _, kwargs in calls:
        env = kwargs["env"]
        assert isinstance(env, dict)
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert env["GIT_ASKPASS"] == "/opt/aila/bin/git-askpass"
        assert "storesupersecret" not in repr(env)


@pytest.mark.parametrize(
    "stderr",
    [
        "fatal: unable to access: SSL certificate problem: unable to get local issuer certificate",
        "server certificate verification failed. CAfile: none",
        "certificate verify failed: self-signed certificate in certificate chain",
    ],
)
def test_tls_failures_are_self_identifying(
    stderr: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    monkeypatch.setattr(git_source.shutil, "which", lambda name: "/usr/bin/git")

    def fail_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(128, argv, stderr=stderr)

    monkeypatch.setattr(git_source.subprocess, "run", fail_run)
    result = server._clone_repo_sync("https://example.test/acme/widgets.git", "main")
    assert result["error_kind"] == "tls_ca_untrusted"
    assert "AUDIT_MCP_ENTERPRISE_CA_DIR" in str(result["error"])


def test_container_entrypoint_persists_ca_git_and_shared_source_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    entrypoint = (root / "docker-entrypoint.sh").read_text(encoding="utf-8")
    dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
    compose = (root / "deploy" / "docker-compose.yml").read_text(encoding="utf-8")
    assert "update-ca-certificates" in entrypoint
    assert "git config --system http.sslCAInfo" in entrypoint
    assert "credential.helper" in entrypoint
    assert "exec gosu audit" in entrypoint
    assert "AUDIT_MCP_CLONE_DIR=/data/vr-sources/git-clones" in dockerfile
    assert "vr_source_staging:/data/vr-sources" in compose
    assert "insteadOf" not in entrypoint
    assert "insteadOf" not in dockerfile


@pytest.mark.skipif(
    not os.environ.get("AUDIT_MCP_TEST_PRIVATE_CA_REPO_URL")
    or not os.environ.get("AUDIT_MCP_TEST_PRIVATE_CA_FILE"),
    reason=(
        "set AUDIT_MCP_TEST_PRIVATE_CA_REPO_URL and AUDIT_MCP_TEST_PRIVATE_CA_FILE "
        "for the private-CA integration check"
    ),
)
def test_real_private_ca_clone(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt-in deployment check against a real Git server on a private chain."""
    monkeypatch.setenv("AUDIT_MCP_CLONE_DIR", str(tmp_path / "clones"))
    monkeypatch.setenv("AUDIT_MCP_GIT_CA_FILE", str(os.environ["AUDIT_MCP_TEST_PRIVATE_CA_FILE"]))
    result = _wait_clone(str(os.environ["AUDIT_MCP_TEST_PRIVATE_CA_REPO_URL"]), "HEAD")
    assert result["status"] == "ready"
    assert isinstance(result.get("resolved_ref"), str)
