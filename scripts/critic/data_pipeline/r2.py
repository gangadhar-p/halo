"""The datasets bucket, with nothing but the standard library: put, get, list, and a link that lets a worker read or
write ONE object for a limited time.

    r2.py ls <prefix>                    name and size of every object under a prefix
    r2.py put <file> <key>               one file
    r2.py get <key> <file>
    r2.py link GET|PUT <key> [seconds]   a signed link (it is a credential for that one object: do not log it)
    r2.py mirror <folder> <prefix> <state.json>   send the files of a folder that changed since the last time

The bucket's two key values are read from the owner's key file at run time and are never printed. A worker in a
sandbox gets only links: each names one object and one method and stops working after its time, so no key of the
bucket ever leaves this machine.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import http.client
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import appdata  # noqa: E402

KEYS = appdata.r2_keys_file()
NAMES = ("DATASETS_R2_KEY_ID", "DATASETS_R2_ACCESS_KEY", "DATASETS_R2_URL", "DATASETS_R2_BUCKET_NAME")
REGION, SERVICE = "auto", "s3"
EMPTY = hashlib.sha256(b"").hexdigest()
# A call is made this often before a dropped connection or a busy answer is a fault. Every verb here may be made
# twice: a put writes the same bytes again, a get and a listing read. On 2026-12-04 one connection the bucket closed
# ("Broken pipe", "Remote end closed connection without response") stopped a worker's start, a shard's way home
# and the throughput count, each of which a second try would have finished.
TRIES = 4
WAITS = (1.0, 3.0, 8.0)  # seconds before the second, the third and the fourth try
LATER = (429, 500, 502, 503, 504)  # answers that say "not now"


class R2Error(RuntimeError):
    pass


def env_file(path: Path) -> dict[str, str]:
    """NAME=value lines of a key file. Values stay in this process."""
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


class Bucket:
    def __init__(self, key_id: str, secret: str, url: str, bucket: str) -> None:
        u = urllib.parse.urlsplit(url)
        self.scheme, self.host = u.scheme or "https", u.netloc
        self.key_id, self.secret, self.bucket = key_id, secret, bucket

    @classmethod
    def from_keys(cls, path: Path = KEYS) -> Bucket:
        v = env_file(path)
        missing = [n for n in NAMES if not v.get(n)]
        if missing:
            raise R2Error(f"the key file {path} has no value for {', '.join(missing)}")
        return cls(*(v[n] for n in NAMES))

    # --- signing (AWS signature version 4) ---

    def _key(self, day: str) -> bytes:
        k = ("AWS4" + self.secret).encode()
        for part in (day, REGION, SERVICE, "aws4_request"):
            k = hmac.new(k, part.encode(), hashlib.sha256).digest()
        return k

    def _path(self, key: str) -> str:
        return "/" + urllib.parse.quote(self.bucket, safe="") + ("/" + urllib.parse.quote(key, safe="/~") if key else "")

    @staticmethod
    def _query(q: dict[str, str]) -> str:
        return "&".join(
            f"{urllib.parse.quote(k, safe='~')}={urllib.parse.quote(v, safe='~')}" for k, v in sorted(q.items())
        )

    def _sign(self, method: str, path: str, query: dict[str, str], headers: dict[str, str], body_sha: str, now: dt.datetime) -> str:
        stamp, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
        names = sorted(h.lower() for h in headers)
        canon = "\n".join(
            [
                method,
                path,
                self._query(query),
                "".join(f"{n}:{' '.join(headers[next(h for h in headers if h.lower() == n)].split())}\n" for n in names),
                ";".join(names),
                body_sha,
            ]
        )
        scope = f"{day}/{REGION}/{SERVICE}/aws4_request"
        to_sign = "\n".join(["AWS4-HMAC-SHA256", stamp, scope, hashlib.sha256(canon.encode()).hexdigest()])
        return hmac.new(self._key(day), to_sign.encode(), hashlib.sha256).hexdigest()

    def link(self, method: str, key: str, seconds: int = 3600, now: dt.datetime | None = None) -> str:
        """A link that allows one method on one object until it expires. Whoever holds it can use it."""
        now = now or dt.datetime.now(dt.UTC)
        stamp, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
        q = {
            "X-Amz-Algorithm": "AWS4-HMAC-SHA256",
            "X-Amz-Credential": f"{self.key_id}/{day}/{REGION}/{SERVICE}/aws4_request",
            "X-Amz-Date": stamp,
            "X-Amz-Expires": str(int(seconds)),
            "X-Amz-SignedHeaders": "host",
        }
        path = self._path(key)
        q["X-Amz-Signature"] = self._sign(method, path, q, {"host": self.host}, "UNSIGNED-PAYLOAD", now)
        return f"{self.scheme}://{self.host}{path}?{self._query(q)}"

    def _call(self, method: str, key: str, query: dict[str, str] | None = None, body: bytes | None = None, timeout: float = 120.0) -> tuple[int, dict[str, str], bytes]:
        query = query or {}
        sha = hashlib.sha256(body).hexdigest() if body is not None else EMPTY
        path = self._path(key)
        url = f"{self.scheme}://{self.host}{path}" + (f"?{self._query(query)}" if query else "")
        fault: Exception | None = None
        for attempt in range(TRIES):
            if attempt:
                time.sleep(WAITS[min(attempt, len(WAITS)) - 1])
            now = dt.datetime.now(dt.UTC)  # signed anew at every try: a signature holds for minutes only
            headers = {"host": self.host, "x-amz-content-sha256": sha, "x-amz-date": now.strftime("%Y%m%dT%H%M%SZ")}
            sig = self._sign(method, path, query, headers, sha, now)
            auth = (
                f"AWS4-HMAC-SHA256 Credential={self.key_id}/{now.strftime('%Y%m%d')}/{REGION}/{SERVICE}/aws4_request, "
                f"SignedHeaders={';'.join(sorted(headers))}, Signature={sig}"
            )
            req = urllib.request.Request(url, data=body, method=method, headers={**headers, "Authorization": auth})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310  the owner's own bucket
                    return r.status, dict(r.headers), r.read()
            except urllib.error.HTTPError as e:
                got = e.code, dict(e.headers), e.read()
                if e.code not in LATER or attempt == TRIES - 1:
                    return got
            except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
                if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
                    raise  # a call that ran out of time has had its time: it is not made four times over
                fault = e
        raise R2Error(f"{method} {key}: no answer in {TRIES} tries: {type(fault).__name__}: {fault}")

    # --- the four verbs ---

    def put(self, key: str, data: bytes) -> None:
        st, _, body = self._call("PUT", key, body=data, timeout=600.0)
        if st not in (200, 201):
            raise R2Error(f"put {key}: HTTP {st} {body[:200]!r}")

    def get(self, key: str) -> bytes | None:
        st, _, body = self._call("GET", key, timeout=600.0)
        if st == 404:
            return None
        if st != 200:
            raise R2Error(f"get {key}: HTTP {st} {body[:200]!r}")
        return body

    def delete(self, key: str) -> None:
        st, _, body = self._call("DELETE", key)
        if st not in (200, 204, 404):
            raise R2Error(f"delete {key}: HTTP {st} {body[:200]!r}")

    def ls(self, prefix: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        token = ""
        while True:
            q = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
            if token:
                q["continuation-token"] = token
            st, _, body = self._call("GET", "", query=q)
            if st != 200:
                raise R2Error(f"list {prefix}: HTTP {st} {body[:200]!r}")
            root = ET.fromstring(body)  # noqa: S314  the bucket's own answer
            ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
            for c in root.findall(f"{ns}Contents"):
                out.append(
                    {
                        "key": c.findtext(f"{ns}Key") or "",
                        "size": int(c.findtext(f"{ns}Size") or 0),
                        "etag": (c.findtext(f"{ns}ETag") or "").strip('"'),
                        "modified": c.findtext(f"{ns}LastModified") or "",
                    }
                )
            token = root.findtext(f"{ns}NextContinuationToken") or ""
            if not token:
                return out


def mirror(bucket: Any, folder: Path, prefix: str, state: Path) -> list[str]:
    """Send every file under a folder that changed since the last time, by its size and time, and remember it in
    the state file after each one. For files too large to send inside the sitter's turn (the training files)."""
    import json  # noqa: PLC0415

    sent: dict[str, list[int]] = json.loads(state.read_text(encoding="utf-8")) if state.is_file() else {}
    out = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        rel = f.relative_to(folder).as_posix()
        st = f.stat()
        sig = [st.st_size, int(st.st_mtime)]
        if sent.get(rel) == sig:
            continue
        bucket.put(f"{prefix.rstrip('/')}/{rel}", f.read_bytes())
        sent[rel] = sig
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text(json.dumps(sent, indent=1), encoding="utf-8")
        out.append(rel)
    return out


def main() -> int:
    verb, args = sys.argv[1], sys.argv[2:]
    b = Bucket.from_keys()
    if verb == "ls":
        rows = b.ls(args[0])
        for r in rows:
            print(f"{r['size']:>12}  {r['key']}")
        print(f"{len(rows)} objects, {sum(r['size'] for r in rows)} bytes")
    elif verb == "put":
        b.put(args[1], Path(args[0]).read_bytes())
    elif verb == "get":
        data = b.get(args[0])
        if data is None:
            print(f"no object is named {args[0]}", file=sys.stderr)
            return 1
        Path(args[1]).write_bytes(data)
    elif verb == "mirror":
        for rel in mirror(b, Path(args[0]), args[1], Path(args[2])):
            print(rel)
    elif verb == "link":
        print(b.link(args[0], args[1], int(args[2]) if len(args) > 2 else 3600))
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
