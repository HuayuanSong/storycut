"""Keyless Commons image search with explicit licensing and bounded downloads."""

import html
import logging
import re
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import httpx
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)
HEADERS = {"User-Agent": "Storycut/0.1 (https://github.com/HuayuanSong/storycut; open-source video editor)"}
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
OPENVERSE_API = "https://api.openverse.org/v1/images/"
HOSTS = {"upload.wikimedia.org", "thumb.wikimedia.org"}
MAX_BYTES = 15_000_000
Image.MAX_IMAGE_PIXELS = 32_000_000


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]*>", "", value))).strip()


@dataclass
class Visual:
    path: Path
    title: str
    creator: str
    license: str
    license_url: str
    source_url: str

    def credit(self) -> dict:
        return {key: value for key, value in asdict(self).items() if key != "path"}


def permitted_license(name: str, url: str) -> bool:
    # Keep the initial export simple: public domain, CC0, or attribution-only.
    parsed = urlparse(url)
    if name.lower() in {"public domain", "cc0", "cc0 1.0"}:
        return True
    return (parsed.hostname == "creativecommons.org" and parsed.path.startswith("/licenses/by/")
            and bool(re.match(r"CC BY(?: |$)", name, re.I)))


def save_image(data: bytes, destination: Path) -> None:
    if len(data) > MAX_BYTES:
        raise ValueError("Each image must be smaller than 15 MB.")
    with Image.open(BytesIO(data)) as image:
        if image.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Use a JPEG, PNG, or WebP image.")
        if image.width * image.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Use an image below 32 megapixels.")
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1920, 1920))
        image.save(destination, "JPEG", quality=92)


def upload_visual(source: str, destination: Path) -> Visual:
    path = Path(source)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Each image must be smaller than 15 MB.")
    try:
        save_image(path.read_bytes(), destination)
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError(f"Could not open {path.name}. Use a valid JPEG, PNG or WebP under 32 megapixels.") from exc
    return Visual(destination, path.name, "User upload", "Provided by user", "", "")


class SearchBusy(ValueError):
    """Commons full-text search is busy, but file lookups can still work."""


def commons_pages(**options) -> dict:
    params = {"action": "query", "format": "json", "prop": "imageinfo",
              "iiprop": "url|extmetadata|size", "iiurlwidth": 1280,
              "iiextmetadatafilter": "Artist|LicenseShortName|LicenseUrl|ObjectName", **options}
    response = httpx.get(COMMONS_API, params=params, headers=HEADERS, timeout=12)
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("Invalid Commons response.")
    if "error" in payload:
        # CirrusSearch can fail even with HTTP 200. Never cache that as zero hits.
        error = payload["error"]
        code = error.get("code") if isinstance(error, dict) else None
        if code == "cirrussearch-too-busy-error" and "retry-after" not in response.headers:
            raise SearchBusy("Commons full-text search is busy.")
        logger.warning("Commons API error (%s)", code)
        raise ValueError("Commons search is unavailable.")
    data = payload.get("query", {})
    pages = data.get("pages", {}) if isinstance(data, dict) else None
    if not isinstance(pages, dict):
        raise ValueError("Invalid Commons pages.")
    return pages


@lru_cache(maxsize=128)
def search_commons(query: str) -> list[dict]:
    params = dict(generator="search", gsrsearch=f"{query} filetype:bitmap", gsrnamespace=6, gsrlimit=40)
    try:
        pages = commons_pages(**params)
    except SearchBusy:
        time.sleep(2)
        pages = commons_pages(**params)
    return sorted(pages.values(), key=lambda item: item.get("index", 0))


@lru_cache(maxsize=128)
def openverse_ids(query: str) -> tuple[str, ...]:
    """Use only the Commons page numbers from the backup index, never its media URLs."""
    params = {"q": query, "source": "wikimedia", "license": "by,cc0,pdm", "mature": "false", "page_size": 12}
    response = httpx.get(OPENVERSE_API, params=params, headers=HEADERS, timeout=8)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("Invalid image index response.")
    ids = []
    for item in data["results"][:12]:
        if not isinstance(item, dict) or item.get("source") != "wikimedia" or item.get("mature"):
            continue
        url = urlparse(str(item.get("foreign_landing_url", "")))
        if url.scheme != "https" or url.hostname != "commons.wikimedia.org":
            continue
        page_id = parse_qs(url.query).get("curid", [""])[0]
        if re.fullmatch(r"[1-9][0-9]{0,11}", page_id):
            ids.append(page_id)
    return tuple(dict.fromkeys(ids))


def backup_pages(query: str) -> list[dict]:
    try:
        ids = openverse_ids(query)
    except (httpx.HTTPError, ValueError) as exc:
        # A failed backup must not prevent the broader Commons search.
        logger.warning("Image index unavailable (%s).", type(exc).__name__)
        return []
    if not ids:
        return []
    # Fetch current licenses, credits and thumbnails directly from Commons.
    pages = commons_pages(pageids="|".join(ids))
    return [pages[key] for key in ids if key in pages and pages[key].get("ns") == 6]


def search_results(queries: list[str]):
    tried_backup = False
    found_pages = False
    try:
        for query in queries:
            try:
                pages = search_commons(query)
            except SearchBusy:
                if tried_backup:
                    break
                tried_backup = True
                # Preserve the specific subject even if it was the broader search that failed.
                logger.warning("Commons search busy after retry. Looking up file IDs through Openverse.")
                pages = backup_pages(queries[0])
            if pages:
                found_pages = True
                yield from pages
    except (httpx.HTTPError, ValueError) as exc:
        raise ValueError("Wikimedia Commons could not complete the image search. Try again later or upload your own images.") from exc
    if tried_backup and not found_pages:
        raise ValueError("Wikimedia Commons search is busy and no suitable backup was found. Try again later or upload your own images.")


def commons_visual(query: str, destination: Path, used: set[str]) -> Visual:
    query = re.sub(r"[^\w\s-]", " ", query)[:100].strip()
    if not query:
        raise ValueError("Enter an image search with a subject or upload your own pictures.")
    # A broader noun search helps when a generated shot description is too specific.
    queries = list(dict.fromkeys([query, " ".join(query.split()[:1])]))
    with httpx.Client(headers=HEADERS, timeout=20, follow_redirects=False) as client:
        attempts = 0
        for page in search_results(queries):
            info = next(iter(page.get("imageinfo", [])), {})
            meta = info.get("extmetadata", {})
            value = lambda key: clean_text(str(meta.get(key, {}).get("value", "")))
            license_name, license_url = value("LicenseShortName"), value("LicenseUrl")
            creator = value("Artist")
            if "{{" in creator or "}}" in creator:
                creator = ""  # Sometimes Commons returns an unexpanded template instead of a credit.
            if not creator and license_name.upper().startswith("CC BY"):
                continue
            url = info.get("thumburl", "")
            if (not permitted_license(license_name, license_url)
                    or urlparse(url).hostname not in HOSTS or urlparse(url).scheme != "https"
                    or info.get("width", 0) < 600 or info.get("height", 0) < 400
                    or page["title"] in used):
                continue
            try:
                attempts += 1
                if attempts > 4:
                    break
                with client.stream("GET", url) as image_response:
                    image_response.raise_for_status()
                    data = bytearray()
                    for block in image_response.iter_bytes():
                        data.extend(block)
                        if len(data) > MAX_BYTES:
                            raise ValueError("Image is too large.")
                save_image(bytes(data), destination)
            except (httpx.HTTPError, OSError, ValueError, Image.DecompressionBombError):
                continue
            used.add(page["title"])
            return Visual(destination, value("ObjectName") or page["title"],
                          creator or "See source page", license_name, license_url,
                          info.get("descriptionurl", ""))
    raise ValueError(f'No suitable reusable image found for “{query}”. Try a broader image search or upload your own pictures.')
