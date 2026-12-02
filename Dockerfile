# audit-mcp source-ingestion and HTTP runtime.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PATH="/opt/venv/bin:$PATH" \
    AUDIT_MCP_CLONE_DIR=/data/vr-sources/git-clones \
    AUDIT_MCP_ENTERPRISE_CA_DIR=/etc/aila/ca

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        gosu \
        openssh-client \
        openssl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/

# trailmark and semble currently declare incompatible tree-sitter-language-
# pack ranges. Install the verified runtime explicitly, then install the
# local package without re-resolving that known-conflicting dependency set.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip wheel setuptools \
    && /opt/venv/bin/pip install trailmark==0.5.0 \
    && /opt/venv/bin/pip install --no-deps semble==0.5.2 \
    && /opt/venv/bin/pip install \
        "model2vec>=0.4.0" \
        vicinity \
        pathspec \
        orjson \
        "questionary>=2,<3" \
        "tree-sitter<0.26,>=0.25" \
        "fastmcp>=2.0.0" \
        "fastapi>=0.115.0" \
        "uvicorn>=0.30.0" \
        "scipy>=1.12.0" \
        "numpy>=1.26.0" \
    && /opt/venv/bin/pip install --no-deps .

COPY docker-entrypoint.sh /usr/local/bin/audit-mcp-entrypoint
RUN chmod 0755 /usr/local/bin/audit-mcp-entrypoint \
    && groupadd --gid 10001 audit \
    && useradd --uid 10001 --gid audit --create-home --home-dir /home/audit \
        --shell /usr/sbin/nologin audit \
    && mkdir -p /data/vr-sources/git-clones /etc/aila/ca /home/audit/.audit-mcp \
    && chown -R audit:audit /data/vr-sources /home/audit

EXPOSE 18822
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://127.0.0.1:18822/health || exit 1

# The entrypoint imports non-secret enterprise roots and writes persistent
# Git config as root, then drops to uid/gid 10001 before starting the server.
ENTRYPOINT ["/usr/local/bin/audit-mcp-entrypoint"]
CMD ["audit-mcp", "--mode", "http", "--host", "0.0.0.0", "--port", "18822"]
