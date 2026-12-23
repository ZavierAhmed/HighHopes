"""Monthly USD-M archive cache. Frozen pilot inputs are read only."""
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from hashlib import sha256
from http.client import IncompleteRead
import re
from time import sleep, time
from urllib.error import HTTPError

from pilot import BASE, fetch, save


def months(start, end):
    first, stop = [datetime.strptime(x, "%Y-%m").replace(tzinfo=UTC) for x in (start, end)]
    if not datetime(2022, 7, 1, tzinfo=UTC) <= first < stop <= datetime(2025, 7, 1, tzinfo=UTC):
        raise ValueError("Choose a nonempty range within July 2022 through June 2025")
    while first < stop:
        after = first.replace(year=first.year + (first.month == 12), month=first.month % 12 + 1)
        yield first.strftime("%Y-%m"), int(first.timestamp()) * 1000, int(after.timestamp()) * 1000
        first = after


def request(url):
    for attempt in range(4):
        delay = 2 ** attempt
        try:
            return fetch(url)
        except (OSError, IncompleteRead) as error:
            if isinstance(error, HTTPError):
                if error.code not in (408, 429, 500, 502, 503, 504):
                    raise
                retry = error.headers.get("Retry-After", "")
                if retry.isdigit():
                    delay = max(delay, int(retry))
                elif retry:
                    delay = max(delay, parsedate_to_datetime(retry).timestamp() - time())
                elif error.code == 429:
                    delay = max(delay, 60)
            if attempt == 3:
                if isinstance(error, HTTPError) and error.code == 429:
                    sleep(delay)
                raise
            print("Retry", url, error, delay, flush=True)
            sleep(delay)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checksum(content, name):
    fields = content.decode("ascii").split()
    if (len(fields) != 2 or fields[1].removeprefix("*") != name
            or not re.fullmatch("[a-fA-F0-9]{64}", fields[0])):
        raise ValueError("Invalid checksum manifest")
    return fields[0].lower()


def expected_hash(path, frozen, url, refresh):
    name = path.name
    check = path.with_suffix(".zip.CHECKSUM")
    original = frozen.with_suffix(".zip.CHECKSUM")
    saved = check.read_bytes() if check.exists() else None
    revision = check.with_suffix(".CHECKSUM.revision")
    if saved:
        try:
            checksum(saved, name)
        except ValueError:
            save(check.with_suffix(".CHECKSUM.invalid"), saved)
            saved = None
    if revision.exists() and not refresh:
        raise ValueError("Unresolved checksum revision. Recheck with --refresh")
    manifest = request(url + ".CHECKSUM") if refresh or not saved else saved
    expected = checksum(manifest, name)
    sources = [original, check] if saved else [original]
    for prior in sources:
        if prior.exists() and checksum(prior.read_bytes(), name) != expected:
            save(revision, manifest)
            raise ValueError(f"Upstream revision or changed local checksum at {prior.name}: {expected}")
    if not saved and not original.exists() and path.exists() and digest(path) != expected:
        save(revision, manifest)
        raise ValueError(
            f"Possible revision of {name}: cached ZIP differs, no prior checksum"
        )
    revision.unlink(missing_ok=True)
    if not saved:
        save(check, manifest)
    return expected


def obtain(data, row, refresh):
    url = row["url"]
    name = url.split("/")[-1]
    path = data / "historical" / "raw" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen = data / "raw" / name
    expected = expected_hash(path, frozen, url, refresh)
    status = "cached"
    if not path.exists() or digest(path) != expected:
        if frozen.exists() and digest(frozen) == expected:
            content = frozen.read_bytes()
            status = "pilot"
        else:
            content = request(url)
            status = "downloaded"
        if sha256(content).hexdigest() != expected:
            raise ValueError("Archive SHA256 mismatch")
        save(path, content)
    row["archive_sha256"] = expected
    return path, status


def entries(symbols, start, end, interval):
    for month, first, stop in months(start, end):
        for symbol in symbols:
            name = f"{symbol}-{interval}-{month}.zip"
            yield dict(symbol=symbol, interval=interval, month=month,
                       url=f"{BASE}/{symbol}/{interval}/{name}"), first, stop
