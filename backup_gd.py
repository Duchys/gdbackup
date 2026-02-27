#!/srv/venv/bin/python3
"""
drive_upload.py - Upload local folders to Google Drive with resumable uploads,
MD5-based deduplication, retry logic, and tqdm progress bars.
"""
from __future__ import annotations  # lets us use type hints like List[str] without importing them at runtime

import argparse     # CLI argument parsing
import fnmatch      # unix-style glob matching for --exclude patterns
import hashlib      # MD5 hashing to compare local vs remote file content
import json         # not used directly but kept for potential future config loading
import logging      # structured log output
import mimetypes    # guess Content-Type from file extension before uploading
import os           # os.walk, os.path.relpath, os.path.exists
import random       # adds jitter to retry delays so clients don't all spike together
import sys          # sys.exit on fatal errors
import time         # time.sleep between retries
from dataclasses import dataclass, field    # clean data containers without boilerplate
from pathlib import Path                    # nicer file path handling than raw strings
from typing import Dict, List, Optional, Tuple  # type hints

from google.oauth2.credentials import Credentials           # holds the OAuth2 access/refresh tokens
from google_auth_oauthlib.flow import InstalledAppFlow      # drives the browser-based OAuth consent flow
from google.auth.transport.requests import Request          # used to refresh an expired token
from googleapiclient.discovery import build                 # builds the Drive API client
from googleapiclient.errors import HttpError                # thrown on 4xx/5xx API responses
from googleapiclient.http import MediaFileUpload            # handles chunked/resumable file uploads
from tqdm import tqdm                                       # progress bars


# tqdm and logging don't play nicely by default — tqdm.write() respects the
# current bar position whereas a normal print/log would just clobber it
class TqdmLoggingHandler(logging.Handler):
    def emit(self, record):
        tqdm.write(self.format(record))  # route all log output through tqdm so bars don't break

logging.basicConfig(level=logging.INFO, format="%(message)s", handlers=[TqdmLoggingHandler()])
logger = logging.getLogger(__name__)  # module-level logger

FOLDER_MIME = "application/vnd.google-apps.folder"  # Drive's magic MIME type for folders


# -- Data structures ----------------------------------------------------------

@dataclass
class RemoteItem:
    id: str                         # Drive file/folder ID
    name: str                       # filename as it appears in Drive
    md5Checksum: Optional[str] = None   # only present for regular files, not folders or Docs
    modifiedTime: Optional[str] = None  # RFC 3339 timestamp, kept in case we want it later


@dataclass
class SyncStats:
    uploaded: int = 0       # files actually sent to Drive this run
    skipped: int = 0        # files already up-to-date (MD5 matched)
    failed: int = 0         # files that errored out and were not uploaded
    bytes_uploaded: int = 0 # total bytes transferred, for the summary line

    def report(self):
        # print a tidy summary at the end of the run
        logger.info(
            "\n── Sync complete ──────────────────────────────\n"
            f"  Uploaded : {self.uploaded} file(s)  ({_fmt_bytes(self.bytes_uploaded)})\n"
            f"  Skipped  : {self.skipped} file(s)  (already up-to-date)\n"
            f"  Failed   : {self.failed} file(s)\n"
            "───────────────────────────────────────────────"
        )


def _fmt_bytes(n: int) -> str:
    # walk up the unit ladder until the number is below 1024
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"  # anything above TB falls through to PB


# -- CLI ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Upload folders to Google Drive.")
    p.add_argument("--credentials", default="credentials.json",
                   help="OAuth2 client-secrets file (default: credentials.json)")
    p.add_argument("--token", default="token.json",
                   help="Cached token file (default: token.json)")
    p.add_argument("--remote-root", default="Cloud Uploads",
                   help="Top-level Drive folder name (default: 'Cloud Uploads')")
    p.add_argument("--src", action="append", default=[],
                   help="Local source file or directory (repeatable)")        # action=append lets you pass --src multiple times
    p.add_argument("--src-file", default=None,
                   help="Text file listing paths to back up, one per line (# comments and blank lines ignored)")
    p.add_argument("--exclude", action="append", default=[],
                   help="Glob pattern to exclude (repeatable)")       # e.g. --exclude "*.pyc" --exclude ".git"
    p.add_argument("--include-hidden", action="store_true",
                   help="Include hidden files and directories (dotfiles)")
    p.add_argument("--dry-run", action="store_true",
                   help="Simulate without making any API changes")
    p.add_argument("--mode", choices=["upsert", "create"], default="upsert",
                   help="upsert=skip/update existing, create=always create (default: upsert)")
    p.add_argument("--chunk-mb", type=int, default=10,
                   help="Resumable-upload chunk size in MB (default: 10)")  # larger = fewer round trips, more RAM
    p.add_argument("--max-retries", type=int, default=8,
                   help="Maximum retries on transient errors (default: 8)")
    p.add_argument("--all-drives", action="store_true",
                   help="Support Shared Drives")
    p.add_argument("--scope", choices=["file", "full"], default="file",
                   help="OAuth scope: 'file' (drive.file) or 'full' (drive) (default: file)")  # 'file' only sees files we create
    p.add_argument("--log-file", default=None,
                   help="Optional path to write a plain-text log")
    return p.parse_args()



# -- Source resolution --------------------------------------------------------

def load_sources(src_cli: List[str], src_file: Optional[str]) -> List[Path]:
    """
    Merge paths from --src flags and --src-file, then deduplicate so that
    if both /mypath and /mypath/test.txt are listed, the file is not uploaded
    twice (the directory walk will already include it).
    """
    raw: List[str] = list(src_cli)  # start with anything passed directly on the CLI

    if src_file:
        src_file_path = Path(src_file)
        if not src_file_path.exists():
            logger.error(f"--src-file '{src_file}' not found.")
            sys.exit(1)
        with src_file_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):  # skip blank lines and comments
                    continue
                raw.append(line)

    # Resolve every path to its absolute, canonical form so comparisons are reliable
    resolved: List[Path] = []
    for p in raw:
        path = Path(p).resolve()
        if not path.exists():
            logger.warning(f"Source '{p}' does not exist — skipping.")
            continue
        resolved.append(path)

    if not resolved:
        return []

    # Deduplication: if a file's parent directory is also in the list, drop the
    # individual file — the directory walk will cover it. Also drop exact duplicates.
    #
    # Strategy: collect the set of all directory sources, then for each path check
    # whether any of those directories is a parent of it.
    dir_sources = {p for p in resolved if p.is_dir()}

    deduped: List[Path] = []
    seen: set = set()  # tracks resolved paths we've already added
    for path in resolved:
        if path in seen:
            continue  # exact duplicate — already in the list
        if path.is_file():
            # check whether any directory source is an ancestor of this file;
            # if so the directory walk will include it, so we can skip it here
            covered = any(
                path.is_relative_to(d) for d in dir_sources
            )
            if covered:
                logger.info(f"Skipping '{path}' — already covered by its parent directory in the source list.")
                continue
        deduped.append(path)
        seen.add(path)

    return deduped

# -- Auth ---------------------------------------------------------------------

def load_creds(credentials_file: str, token_file: str, scopes: List[str]) -> Credentials:
    creds: Optional[Credentials] = None

    if os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, scopes)  # load cached token from disk

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())  # token expired but we have a refresh token — silently renew it
        else:
            # First run — opens a browser tab for the OAuth consent screen
            flow = InstalledAppFlow.from_client_secrets_file(credentials_file, scopes)
            creds = flow.run_local_server(port=0)  # port=0 picks a random free port
        with open(token_file, "w") as f:
            f.write(creds.to_json())  # cache the token so next run skips the browser step

    return creds


# -- Retry helper -------------------------------------------------------------

# These are the status codes worth retrying; everything else is a real error
RETRYABLE_STATUSES = {429, 500, 502, 503, 504}  # rate limit + transient server errors


def call_with_retries(fn, max_retries: int):
    for attempt in range(max_retries + 1):  # +1 so attempt 0 is the first real try
        try:
            return fn()  # call the lambda and return immediately if it works
        except HttpError as e:
            if e.resp.status not in RETRYABLE_STATUSES or attempt >= max_retries:
                raise  # non-retryable error or out of attempts — let it bubble up
            # Jitter keeps hammering clients from all spiking at the same time
            delay = min(60, (2 ** attempt) + random.random())  # exponential back-off, capped at 60s
            logger.warning(f"HTTP {e.resp.status} — retrying in {delay:.1f}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(delay)


# -- Drive helpers ------------------------------------------------------------

def list_children(
    service, parent_id: str, all_drives: bool, max_retries: int
) -> Dict[str, RemoteItem]:
    """Fetch all non-trashed children of a folder and return them keyed by name."""
    items: Dict[str, RemoteItem] = {}  # name → RemoteItem, built up across pages
    page_token = None  # Drive paginates results; None means "first page"

    while True:
        resp = call_with_retries(
            # pt=page_token captures the current value; without this the lambda
            # would close over the variable and always see its final value
            lambda pt=page_token: service.files().list(
                q=f"'{parent_id}' in parents and trashed=false",   # only direct children, skip trash
                fields="nextPageToken, files(id, name, md5Checksum, modifiedTime)",  # only fetch what we need
                includeItemsFromAllDrives=all_drives,  # needed for Shared Drive support
                supportsAllDrives=all_drives,
                pageToken=pt,       # None on first call, then the token Drive gives us
                pageSize=1000,      # max allowed — fewer round trips on big folders
            ).execute(),
            max_retries,
        )
        for f in resp.get("files", []):
            items[f["name"]] = RemoteItem(  # build a RemoteItem for each child
                f["id"], f["name"], f.get("md5Checksum"), f.get("modifiedTime")
            )
        page_token = resp.get("nextPageToken")  # None if this was the last page
        if not page_token:
            break  # no more pages, we have everything

    return items


def ensure_folder(
    service, name: str, parent_id: str, all_drives: bool, max_retries: int, dry_run: bool
) -> str:
    """Return the ID of *name* under *parent_id*, creating it if it doesn't exist."""

    # Drive's query language uses single quotes as string delimiters, so any
    # literal single quote in the name needs escaping (backslash first)
    name_esc = name.replace("\\", "\\\\").replace("'", "\\'")
    q = (
        f"mimeType='{FOLDER_MIME}' and name='{name_esc}' "
        f"and trashed=false and '{parent_id}' in parents"  # exact match inside the right parent
    )

    resp = call_with_retries(
        lambda: service.files().list(
            q=q,
            fields="files(id)",  # we only need the ID to return
            includeItemsFromAllDrives=all_drives,
            supportsAllDrives=all_drives,
        ).execute(),
        max_retries,
    )

    files = resp.get("files", [])
    if files:
        return files[0]["id"]  # folder already exists, hand back its ID

    if dry_run:
        # Return a sentinel so callers know not to issue real API calls against it
        return f"__dryrun__{parent_id}__{name}"

    # Folder doesn't exist yet — create it
    folder_id = call_with_retries(
        lambda: service.files().create(
            body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
            fields="id",
            supportsAllDrives=all_drives,
        ).execute(),
        max_retries,
    )["id"]

    logger.info(f"Created folder '{name}' ({folder_id})")
    return folder_id


def compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        # 64 KB chunks — small enough to be memory-friendly, big enough to be fast
        for chunk in iter(lambda: f.read(65536), b""):  # b"" is the sentinel that stops iteration
            h.update(chunk)  # feed each chunk into the hash incrementally
    return h.hexdigest()  # final hex digest to compare against Drive's md5Checksum field


# -- Upload -------------------------------------------------------------------

def upload_file(
    service,
    local_file: Path,
    parent_id: str,
    existing: Optional[RemoteItem],  # None if the file doesn't exist on Drive yet
    args: argparse.Namespace,
    stats: SyncStats,
) -> None:
    # The file could have been deleted or moved since the initial scan
    if not local_file.exists():
        logger.warning(f"Skipping '{local_file}' — file no longer exists.")
        stats.failed += 1
        return

    file_size = local_file.stat().st_size  # bytes, used for the progress bar total

    # Skip the upload entirely if Drive already has the same bytes
    if existing and args.mode == "upsert" and existing.md5Checksum:
        if compute_md5(local_file) == existing.md5Checksum:  # hashes match = content identical
            logger.debug(f"Skipping '{local_file.name}' — MD5 match.")
            stats.skipped += 1
            return

    if args.dry_run:
        action = "UPDATE" if (existing and args.mode == "upsert") else "CREATE"  # tell the user what would happen
        logger.info(f"[dry-run] {action} {local_file}")
        stats.uploaded += 1         # count it as "would have uploaded"
        stats.bytes_uploaded += file_size
        return

    mime, _ = mimetypes.guess_type(str(local_file))  # e.g. "image/jpeg", None if unknown
    media = MediaFileUpload(
        str(local_file),
        mimetype=mime or "application/octet-stream",  # fallback MIME for unknown types
        resumable=True,                               # enables chunked upload with progress tracking
        chunksize=args.chunk_mb * 1024 * 1024,        # convert MB → bytes
    )

    if existing and args.mode == "upsert":
        # file already on Drive — update it in place, keeping the same ID
        request = service.files().update(
            fileId=existing.id,
            media_body=media,
            supportsAllDrives=args.all_drives,
        )
    else:
        # new file — create it under the correct parent folder
        request = service.files().create(
            body={"name": local_file.name, "parents": [parent_id]},
            media_body=media,
            fields="id",            # only need the ID back, saves bandwidth
            supportsAllDrives=args.all_drives,
        )

    desc = local_file.name[:30].ljust(30)  # truncate + pad so all bars line up neatly
    with tqdm(
        total=file_size,
        unit="B",
        unit_scale=True,    # auto-converts to KB/MB/GB in the display
        desc=f"  ↳ {desc}",
        leave=False,        # erase the bar when done so only the master bar stays
        miniters=1,         # update on every chunk regardless of speed
    ) as pbar:
        response = None     # Drive returns None until the final chunk is acknowledged
        last_progress = 0   # tracks how many bytes we've already added to the bar
        attempt = 0         # retry counter, separate from call_with_retries since we're mid-stream

        while response is None:
            try:
                status, response = request.next_chunk()  # upload one chunk; response is None until complete
                if status:
                    new_progress = status.resumable_progress   # cumulative bytes Drive has received
                    pbar.update(new_progress - last_progress)  # advance bar by the delta
                    last_progress = new_progress
                attempt = 0  # successful chunk — reset so a later failure gets a full retry budget
            except HttpError as e:
                if e.resp.status not in RETRYABLE_STATUSES or attempt >= args.max_retries:
                    stats.failed += 1
                    raise  # unrecoverable — let sync_source log it and move on
                delay = min(60, (2 ** attempt) + random.random())
                logger.warning(
                    f"Chunk upload HTTP {e.resp.status} for '{local_file.name}' "
                    f"— retrying in {delay:.1f}s (attempt {attempt + 1}/{args.max_retries})"
                )
                time.sleep(delay)
                attempt += 1

        # Drive doesn't always report the last chunk via status, so nudge the
        # bar to 100% manually rather than leaving it one chunk short
        pbar.update(file_size - last_progress)

    stats.uploaded += 1
    stats.bytes_uploaded += file_size


# -- Folder traversal ---------------------------------------------------------

def is_excluded(rel_path: str, exclude_globs: List[str], include_hidden: bool) -> bool:
    parts = rel_path.split("/")  # split so we can inspect each component individually

    # Dotfiles anywhere in the path count as hidden, not just at the top level
    if not include_hidden and any(p.startswith(".") for p in parts if p):
        return True  # e.g. "src/.cache/foo.json" is hidden even if foo.json itself isn't

    # Match against both the full relative path and just the filename so patterns
    # like "*.pyc" work without needing to write "**/*.pyc"
    basename = parts[-1]
    for pattern in exclude_globs:
        if fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(basename, pattern):
            return True

    return False


def collect_files(
    local_dir: Path, exclude_globs: List[str], include_hidden: bool
) -> List[Path]:
    result: List[Path] = []
    # OS-generated junk that's never worth uploading
    SKIP_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}

    for root, dirs, files in os.walk(local_dir, topdown=True):
        rel_root = os.path.relpath(root, local_dir).replace("\\", "/")  # normalize Windows separators
        if rel_root == ".":
            rel_root = ""  # root itself gets an empty prefix so paths don't start with "./"

        # Mutating dirs[:] in topdown mode tells os.walk not to descend into
        # excluded directories at all — much cheaper than filtering after the fact
        dirs[:] = sorted(  # sorted keeps output deterministic across platforms
            d for d in dirs
            if not is_excluded(f"{rel_root}/{d}".lstrip("/"), exclude_globs, include_hidden)
        )

        for fname in sorted(files):  # sort for deterministic upload order
            if fname in SKIP_NAMES:
                continue  # never upload OS clutter regardless of exclude rules
            rel_file = f"{rel_root}/{fname}".lstrip("/")  # relative path from local_dir root
            if not is_excluded(rel_file, exclude_globs, include_hidden):
                result.append(Path(root) / fname)  # store absolute path for later stat/open calls

    return result


def resolve_remote_path(
    service,
    parts: List[str],           # e.g. ["subdir", "nested", "file.txt"]
    root_id: str,               # Drive ID of the sync root folder
    folder_cache: Dict[str, str],                       # "subdir/nested" → Drive folder ID
    children_cache: Dict[str, Dict[str, RemoteItem]],   # Drive folder ID → {filename: RemoteItem}
    args: argparse.Namespace,
) -> Tuple[str, Optional[RemoteItem]]:
    """
    Walk the path components against Drive, creating folders as needed.
    Returns (immediate_parent_id, existing_remote_file_or_None).
    Both caches are mutated in place so the caller accumulates them across files.
    """
    curr_parent = root_id  # start walking from the sync root

    for i, component in enumerate(parts[:-1]):  # everything except the filename is a folder
        folder_path = "/".join(parts[: i + 1])  # build incremental path key e.g. "subdir", "subdir/nested"
        if folder_path not in folder_cache:
            # haven't seen this folder yet — create it on Drive if needed and cache the ID
            folder_cache[folder_path] = ensure_folder(
                service, component, curr_parent,
                args.all_drives, args.max_retries, args.dry_run
            )
        curr_parent = folder_cache[folder_path]  # step down into this folder for the next iteration

    existing: Optional[RemoteItem] = None
    if args.mode == "upsert" and not curr_parent.startswith("__dryrun__"):
        # Fetch children lazily and cache — this is the main reason the original
        # code was slow; it was hitting the API once per file instead of once per folder
        if curr_parent not in children_cache:
            children_cache[curr_parent] = list_children(
                service, curr_parent, args.all_drives, args.max_retries
            )
        existing = children_cache[curr_parent].get(parts[-1])  # None if file is new

    return curr_parent, existing


def sync_source(
    service,
    source: Path,           # can be a single file or a directory
    remote_parent_id: str,
    args: argparse.Namespace,
    stats: SyncStats,
) -> None:
    source = source.resolve()  # normalize symlinks and relative components

    if source.is_file():
        # single-file source — treat the file's parent dir as the local root so
        # the file lands directly in remote_parent_id with no extra nesting
        logger.info(f"\nUploading file '{source}' …")
        folder_cache: Dict[str, str] = {"": remote_parent_id}
        children_cache: Dict[str, Dict[str, RemoteItem]] = {}
        try:
            parent_id, existing = resolve_remote_path(
                service, [source.name], remote_parent_id,
                folder_cache, children_cache, args
            )
            upload_file(service, source, parent_id, existing, args, stats)
        except HttpError as e:
            logger.error(f"Failed to upload '{source}': {e}")
            stats.failed += 1
        except Exception as e:
            logger.error(f"Unexpected error for '{source}': {e}")
            stats.failed += 1
        return

    # directory source — walk the whole tree
    logger.info(f"\nScanning '{source}' …")

    all_files = collect_files(source, args.exclude, args.include_hidden)  # full list before we start

    if not all_files:
        logger.info("  Nothing to upload.")
        return

    folder_cache = {"": remote_parent_id}   # seed with root so parts[:-1]==[] resolves correctly
    children_cache = {}                      # populated on first visit to each folder

    with tqdm(all_files, desc=f"Syncing {source.name}", unit="file") as master_pbar:
        for fpath in master_pbar:
            rel_parts = (
                os.path.relpath(fpath, source)
                .replace("\\", "/")   # normalize Windows backslashes
                .split("/")           # ["subdir", "file.txt"] or just ["file.txt"]
            )
            master_pbar.set_postfix_str(rel_parts[-1][:40], refresh=False)  # show current filename without flickering

            try:
                parent_id, existing = resolve_remote_path(
                    service, rel_parts, remote_parent_id,
                    folder_cache, children_cache, args
                )
                upload_file(service, fpath, parent_id, existing, args, stats)
            except HttpError as e:
                logger.error(f"Failed to upload '{fpath}': {e}")
                stats.failed += 1   # log and continue — one bad file shouldn't kill the whole run
            except Exception as e:
                logger.error(f"Unexpected error for '{fpath}': {e}")
                stats.failed += 1


# -- Entry point --------------------------------------------------------------

def main() -> None:
    args = parse_args()

    if args.log_file:
        fh = logging.FileHandler(args.log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))  # timestamps in the file log
        logging.getLogger().addHandler(fh)  # attach alongside the tqdm handler
        logger.info(f"Logging to '{args.log_file}'")

    # collect and deduplicate sources from both --src flags and --src-file
    sources = load_sources(args.src, args.src_file)

    if not sources:
        logger.error("No valid sources found. Use --src <path> or --src-file <file>.")
        sys.exit(1)  # nothing to do — bail early with a non-zero exit code

    logger.info(f"Sources to sync: {len(sources)}")
    for s in sources:
        logger.info(f"  {s}")  # print the resolved list so the user can sanity-check it

    scopes = [
        "https://www.googleapis.com/auth/drive"
        + (".file" if args.scope == "file" else "")  # drive.file = only files we create; drive = full access
    ]

    creds = load_creds(args.credentials, args.token, scopes)
    service = build("drive", "v3", credentials=creds, cache_discovery=False)  # cache_discovery=False avoids a stale-cache bug

    # make sure the top-level destination folder exists before we start uploading
    root_id = ensure_folder(
        service, args.remote_root, "root",
        args.all_drives, args.max_retries, args.dry_run
    )
    logger.info(f"Remote root '{args.remote_root}' → {root_id}")

    stats = SyncStats()  # single stats object shared across all sources

    for source in sources:
        sync_source(service, source, root_id, args, stats)

    stats.report()  # print uploaded/skipped/failed summary


if __name__ == "__main__":
    main()
