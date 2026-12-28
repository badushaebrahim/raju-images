"""Git commit, push, and raw.githubusercontent.com accessibility verification."""

import subprocess
from typing import Any
import httpx

from app.config import BASE_DIR


def _run_git(args: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def git_status() -> dict[str, Any]:
    """Return short git status and current HEAD commit."""
    _, status_out, _ = _run_git(["status", "--short"])
    _, branch_out, _ = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    _, head_out, _ = _run_git(["rev-parse", "--short", "HEAD"])
    lines = [line for line in status_out.splitlines() if line.strip()]
    return {
        "branch": branch_out or "main",
        "head": head_out or "",
        "dirty_count": len(lines),
        "changes": lines[:100],
    }


def commit_and_push(message: str = "chore: update generated workout images") -> dict[str, Any]:
    """Stage images/, metadata/, and app changes, commit if needed, and push to origin main."""
    code, out, err = _run_git(["add", "-A", "images", "metadata"])
    if code != 0:
        return {"ok": False, "step": "git add", "stdout": out, "stderr": err}

    _, diff_status, _ = _run_git(["status", "--short"])
    committed = False
    if diff_status.strip():
        code, out, err = _run_git(["commit", "-m", message])
        if code != 0 and "nothing to commit" not in (out + err).lower():
            return {"ok": False, "step": "git commit", "stdout": out, "stderr": err}
        committed = code == 0

    code, out, err = _run_git(["push", "origin", "main"])
    if code != 0:
        return {"ok": False, "step": "git push", "stdout": out, "stderr": err}

    return {
        "ok": True,
        "committed": committed,
        "stdout": out,
        "stderr": err,
        "status": git_status(),
    }


def check_cdn_urls(urls: list[str]) -> list[dict[str, Any]]:
    """Verify HTTP accessibility of raw.githubusercontent.com image URLs."""
    results: list[dict[str, Any]] = []
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        for url in urls:
            try:
                resp = client.head(url)
                if resp.status_code == 405:
                    resp = client.get(url)
                results.append(
                    {
                        "url": url,
                        "status": resp.status_code,
                        "ok": 200 <= resp.status_code < 300,
                        "content_type": resp.headers.get("content-type", ""),
                    }
                )
            except Exception as exc:
                results.append({"url": url, "status": 0, "ok": False, "error": str(exc)})
    return results
