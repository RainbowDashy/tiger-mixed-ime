#!/usr/bin/env python3
"""Helper for atomic GitHub Release asset staging, verification, promotion, and cleanup.

Uses GitHub REST API endpoints addressed by numeric release_id (avoiding tag-lookup
replication lag on freshly created draft releases) and streams asset uploads/downloads
via curl/curl.exe with credentials passed over stdin (`-K -`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from urllib.parse import quote


API_VERSION = "2022-11-28"


def curl_bin() -> str:
    return "curl.exe" if os.name == "nt" else "curl"


def get_token() -> str:
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
    if not token:
        raise RuntimeError("Missing GH_TOKEN or GITHUB_TOKEN environment variable")
    return token


def _curl_auth_config(token: str) -> bytes:
    # Escape backslashes and double quotes for curl config file syntax.
    escaped = token.replace("\\", "\\\\").replace('"', '\\"')
    return f'header = "Authorization: Bearer {escaped}"\n'.encode("utf-8")


def _run_curl(
    args: list[str],
    token: str,
    *,
    expect_http_code: bool = True,
) -> tuple[int, str]:
    cmd = [curl_bin(), "-sS", "-g", "-K", "-"]
    if expect_http_code:
        cmd.extend(["-w", "\n%{http_code}"])
    cmd.extend(args)
    proc = subprocess.run(
        cmd,
        input=_curl_auth_config(token),
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        stderr = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"curl exited {proc.returncode}: {stderr}")
    stdout = proc.stdout.decode("utf-8", errors="replace")
    if not expect_http_code:
        return 0, stdout
    body, sep, code_str = stdout.rpartition("\n")
    if not sep:
        code_str, body = stdout.strip(), ""
    try:
        status = int(code_str.strip())
    except ValueError as exc:
        raise RuntimeError(f"Unexpected curl HTTP status output: {stdout!r}") from exc
    return status, body


def api_json(
    method: str,
    url: str,
    token: str,
    *,
    allow_404: bool = False,
) -> tuple[int, Any]:
    args = [
        "-X",
        method,
        "-H",
        "Accept: application/vnd.github+json",
        "-H",
        f"X-GitHub-Api-Version: {API_VERSION}",
        "--connect-timeout",
        "20",
        "--max-time",
        "120",
        url,
    ]
    status, body = _run_curl(args, token, expect_http_code=True)
    if allow_404 and status == 404:
        return 404, None
    if status < 200 or status >= 300:
        raise RuntimeError(f"{method} {url} failed with HTTP {status}: {body[:500]}")
    if not body.strip():
        return status, None
    return status, json.loads(body)


def list_release_assets(
    api_base: str, repo: str, release_id: str, token: str
) -> list[dict[str, Any]]:
    assets: list[dict[str, Any]] = []
    page = 1
    while True:
        url = (
            f"{api_base.rstrip('/')}/repos/{repo}/releases/{release_id}/assets"
            f"?per_page=100&page={page}"
        )
        _, batch = api_json("GET", url, token)
        if not isinstance(batch, list):
            raise RuntimeError(f"Expected JSON list of assets from {url}, got {type(batch)}")
        assets.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return assets


def delete_asset_by_name(
    api_base: str, repo: str, release_id: str, name: str, token: str
) -> bool:
    deleted = False
    for asset in list_release_assets(api_base, repo, release_id, token):
        if asset.get("name") == name:
            asset_id = asset["id"]
            del_url = f"{api_base.rstrip('/')}/repos/{repo}/releases/assets/{asset_id}"
            api_json("DELETE", del_url, token, allow_404=True)
            print(f"[clobber] Deleted existing asset '{name}' (id={asset_id}) on release {release_id}", flush=True)
            deleted = True
    return deleted


def upload_one_asset(
    api_base: str,
    upload_base: str,
    repo: str,
    release_id: str,
    file_path: Path,
    token: str,
    *,
    clobber: bool,
    existing_asset_ids: list[int] | None = None,
    retries: int,
) -> None:
    if not file_path.is_file():
        raise FileNotFoundError(f"Asset file not found: {file_path}")
    local_size = file_path.stat().st_size
    if local_size <= 0:
        raise RuntimeError(f"Refusing to upload empty asset: {file_path}")

    name = file_path.name
    enc_name = quote(name, safe="")
    upload_url = (
        f"{upload_base.rstrip('/')}/repos/{repo}/releases/{release_id}/assets"
        f"?name={enc_name}"
    )

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if attempt > 1:
                delete_asset_by_name(api_base, repo, release_id, name, token)
            elif clobber:
                if existing_asset_ids is not None:
                    for old_id in existing_asset_ids:
                        del_url = f"{api_base.rstrip('/')}/repos/{repo}/releases/assets/{old_id}"
                        api_json("DELETE", del_url, token, allow_404=True)
                        print(
                            f"[clobber] Deleted existing asset '{name}' (id={old_id}) on release {release_id}",
                            flush=True,
                        )
                else:
                    delete_asset_by_name(api_base, repo, release_id, name, token)

            status, body = _run_curl(
                [
                    "-X",
                    "POST",
                    "-H",
                    "Accept: application/vnd.github+json",
                    "-H",
                    f"X-GitHub-Api-Version: {API_VERSION}",
                    "-H",
                    "Content-Type: application/octet-stream",
                    "-H",
                    "Expect:",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "600",
                    "-T",
                    str(file_path),
                    upload_url,
                ],
                token,
                expect_http_code=True,
            )
            if status == 422:
                # Duplicate or interrupted 'starter' asset: clobber and retry immediately.
                delete_asset_by_name(api_base, repo, release_id, name, token)
                raise RuntimeError(f"HTTP 422 (already exists) uploading {name}: {body[:300]}")
            if status not in (200, 201):
                raise RuntimeError(f"HTTP {status} uploading {name}: {body[:300]}")

            payload = json.loads(body) if body.strip() else {}
            state = payload.get("state")
            remote_size = payload.get("size")
            if state != "uploaded":
                raise RuntimeError(f"Uploaded asset {name} has unexpected state={state!r}")
            if remote_size != local_size:
                raise RuntimeError(
                    f"Uploaded asset {name} size mismatch: local={local_size} remote={remote_size}"
                )
            print(
                f"[upload] {name} ({local_size:,} B) -> release {release_id} OK",
                flush=True,
            )
            return
        except Exception as exc:
            last_err = exc
            if attempt == retries:
                break
            wait_s = min(5 * attempt, 15)
            print(
                f"[upload] Retry {attempt}/{retries} for {name} in {wait_s}s after error: {exc}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)

    raise RuntimeError(f"Failed to upload {name} after {retries} attempts: {last_err}")


def read_expected_names(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise RuntimeError(f"No expected asset names found in {path}")
    return names


def cmd_upload(args: argparse.Namespace) -> int:
    token = get_token()
    files = [Path(p) for p in args.files]
    if not files:
        raise RuntimeError("No files passed to upload")

    existing_by_name: dict[str, list[int]] | None = None
    if args.clobber:
        existing_by_name = {}
        for asset in list_release_assets(args.api_base, args.repo, args.release_id, token):
            aname = asset.get("name")
            if aname:
                existing_by_name.setdefault(aname, []).append(asset["id"])

    workers = max(1, min(args.workers, len(files)))
    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                upload_one_asset,
                args.api_base,
                args.upload_base,
                args.repo,
                args.release_id,
                fp,
                token,
                clobber=args.clobber,
                existing_asset_ids=(
                    existing_by_name.get(fp.name, []) if existing_by_name is not None else None
                ),
                retries=args.retries,
            ): fp
            for fp in files
        }
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                errors.append(exc)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    return 0


def cmd_verify_staged(args: argparse.Namespace) -> int:
    token = get_token()
    expected = read_expected_names(Path(args.expected_file))
    assets = list_release_assets(args.api_base, args.repo, args.release_id, token)
    by_name = {a["name"]: a for a in assets if "name" in a}

    missing = []
    for name in expected:
        asset = by_name.get(name)
        if not asset:
            missing.append(f"{name} (missing)")
        elif asset.get("state") != "uploaded":
            missing.append(f"{name} (state={asset.get('state')!r})")
        elif int(asset.get("size", 0)) <= 0:
            missing.append(f"{name} (size={asset.get('size')})")
    if missing:
        print(
            f"ERROR: Staged release {args.release_id} failed verification: {', '.join(missing)}",
            file=sys.stderr,
        )
        return 1
    print(
        f"[verify] All {len(expected)} expected assets verified on release {args.release_id}.",
        flush=True,
    )
    return 0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def download_one_asset(
    api_base: str,
    repo: str,
    asset: dict[str, Any],
    out_dir: Path,
    token: str,
    *,
    retries: int,
) -> Path:
    name = asset["name"]
    asset_id = asset["id"]
    expected_size = int(asset.get("size", 0))
    dest = out_dir / name
    tmp = out_dir / f".{name}.tmp"
    url = f"{api_base.rstrip('/')}/repos/{repo}/releases/assets/{asset_id}"

    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            tmp.unlink(missing_ok=True)
            status, _ = _run_curl(
                [
                    "-L",
                    "-H",
                    "Accept: application/octet-stream",
                    "-H",
                    f"X-GitHub-Api-Version: {API_VERSION}",
                    "--connect-timeout",
                    "20",
                    "--max-time",
                    "600",
                    "-o",
                    str(tmp),
                    url,
                ],
                token,
                expect_http_code=True,
            )
            if status < 200 or status >= 300:
                raise RuntimeError(f"HTTP {status} downloading {name} (id={asset_id})")
            got_size = tmp.stat().st_size if tmp.is_file() else 0
            if expected_size > 0 and got_size != expected_size:
                raise RuntimeError(
                    f"Downloaded {name} size mismatch: expected={expected_size} got={got_size}"
                )
            os.replace(tmp, dest)
            print(f"[download] {name} ({got_size:,} B) OK", flush=True)
            return dest
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                break
            wait_s = min(5 * attempt, 15)
            print(
                f"[download] Retry {attempt}/{retries} for {name} in {wait_s}s: {exc}",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(wait_s)
    raise RuntimeError(f"Failed to download {name} after {retries} attempts: {last_err}")


def cmd_download(args: argparse.Namespace) -> int:
    token = get_token()
    expected = read_expected_names(Path(args.expected_file))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = list_release_assets(args.api_base, args.repo, args.release_id, token)
    by_name = {a["name"]: a for a in assets if a.get("state") == "uploaded"}

    to_fetch: list[dict[str, Any]] = []
    for name in expected:
        if name not in by_name:
            print(
                f"ERROR: Expected uploaded asset '{name}' not found on release {args.release_id}",
                file=sys.stderr,
            )
            return 1
        to_fetch.append(by_name[name])

    workers = max(1, min(args.workers, len(to_fetch)))
    errors: list[Exception] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                download_one_asset,
                args.api_base,
                args.repo,
                asset,
                out_dir,
                token,
                retries=args.retries,
            ): asset["name"]
            for asset in to_fetch
        }
        for fut in as_completed(futs):
            try:
                fut.result()
            except Exception as exc:
                errors.append(exc)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.sha256_file:
        sums_path = Path(args.sha256_file)
        checked = 0
        for raw in sums_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) != 2:
                raise RuntimeError(f"Malformed SHA256SUMS line: {raw!r}")
            want_hash, fname = parts[0].lower(), parts[1].lstrip("*").strip()
            fpath = out_dir / fname
            if not fpath.is_file():
                raise RuntimeError(f"Missing downloaded file for checksum verification: {fname}")
            got_hash = sha256_file(fpath)
            if got_hash != want_hash:
                raise RuntimeError(
                    f"SHA-256 mismatch for {fname}: expected {want_hash}, got {got_hash}"
                )
            checked += 1
        print(f"[verify] Verified SHA-256 checksums for {checked} staged assets.", flush=True)
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    token = get_token()
    keep = set(read_expected_names(Path(args.keep_file)))
    for extra in args.keep_name:
        keep.add(extra)

    assets = list_release_assets(args.api_base, args.repo, args.release_id, token)
    pruned = 0
    for asset in assets:
        name = asset.get("name", "")
        if name and name not in keep:
            asset_id = asset["id"]
            del_url = f"{args.api_base.rstrip('/')}/repos/{args.repo}/releases/assets/{asset_id}"
            api_json("DELETE", del_url, token, allow_404=True)
            print(f"[prune] Deleted stale asset '{name}' (id={asset_id})", flush=True)
            pruned += 1
    print(f"[prune] Removed {pruned} stale asset(s) from release {args.release_id}.", flush=True)
    return 0


def cmd_delete_draft(args: argparse.Namespace) -> int:
    token = get_token()
    url = f"{args.api_base.rstrip('/')}/repos/{args.repo}/releases/{args.release_id}"
    status, data = api_json("GET", url, token, allow_404=True)
    if status == 404 or data is None:
        print(f"[cleanup] Draft release {args.release_id} already removed.", flush=True)
        return 0
    if data.get("draft") is not True:
        print(
            f"[cleanup] Release {args.release_id} is not a draft (draft={data.get('draft')!r}); refusing to delete.",
            flush=True,
        )
        return 0
    api_json("DELETE", url, token, allow_404=True)
    print(f"[cleanup] Deleted temporary draft release {args.release_id}.", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Atomic GitHub Release asset staging helper")
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    p.add_argument("--api-base", default=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    p.add_argument(
        "--upload-base",
        default=os.environ.get("GITHUB_UPLOADS_URL", "https://uploads.github.com"),
    )

    sub = p.add_subparsers(dest="cmd", required=True)

    p_up = sub.add_parser("upload", help="Upload asset files in parallel to a release_id")
    p_up.add_argument("--release-id", required=True)
    p_up.add_argument("--workers", type=int, default=4)
    p_up.add_argument("--retries", type=int, default=3)
    p_up.add_argument("--clobber", action="store_true")
    p_up.add_argument("files", nargs="+")
    p_up.set_defaults(func=cmd_upload)

    p_ver = sub.add_parser("verify-staged", help="Verify all expected assets are uploaded")
    p_ver.add_argument("--release-id", required=True)
    p_ver.add_argument("--expected-file", required=True)
    p_ver.set_defaults(func=cmd_verify_staged)

    p_dl = sub.add_parser("download", help="Download staged assets in parallel and verify SHA-256")
    p_dl.add_argument("--release-id", required=True)
    p_dl.add_argument("--expected-file", required=True)
    p_dl.add_argument("--out-dir", required=True)
    p_dl.add_argument("--sha256-file", default="")
    p_dl.add_argument("--workers", type=int, default=4)
    p_dl.add_argument("--retries", type=int, default=3)
    p_dl.set_defaults(func=cmd_download)

    p_prune = sub.add_parser("prune", help="Delete assets not in expected keep list")
    p_prune.add_argument("--release-id", required=True)
    p_prune.add_argument("--keep-file", required=True)
    p_prune.add_argument("--keep-name", action="append", default=[])
    p_prune.set_defaults(func=cmd_prune)

    p_del = sub.add_parser("delete-draft", help="Delete a release strictly if draft == true")
    p_del.add_argument("--release-id", required=True)
    p_del.set_defaults(func=cmd_delete_draft)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.repo:
        print("ERROR: --repo or GITHUB_REPOSITORY is required", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
