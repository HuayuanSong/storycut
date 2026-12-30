from io import BytesIO

import httpx
import pytest
from PIL import Image

from storycut import media
from storycut.media import clean_text, commons_visual, permitted_license, save_image, search_commons, upload_visual


def test_license_policy_excludes_sharealike_and_unknown_terms():
    assert permitted_license("Public domain", "")
    assert permitted_license("CC BY 4.0", "https://creativecommons.org/licenses/by/4.0/")
    assert not permitted_license("CC BY-SA 4.0", "https://creativecommons.org/licenses/by-sa/4.0/")
    assert not permitted_license("CC BY 4.0", "https://example.com/licenses/by/4.0/")


def test_metadata_html_is_plain_text():
    assert clean_text('<a href="https://example.com">A &amp; B</a>\n') == "A & B"


def test_malformed_upload_gives_an_actionable_message(tmp_path):
    source = tmp_path / "photo.jpg"
    source.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="photo.jpg.*JPEG"):
        upload_visual(str(source), tmp_path / "dest.jpg")


def test_commons_temporary_error_is_not_cached_as_empty_search(monkeypatch, tmp_path):
    def request(url, **kwargs):
        return httpx.Response(200, json={"error": {"code": "maxlag"}}, request=httpx.Request("GET", url))
    monkeypatch.setattr(httpx, "get", request)
    search_commons.cache_clear()
    with pytest.raises(ValueError, match="Wikimedia Commons"):
        commons_visual("trees", tmp_path / "trees.jpg", set())
    assert search_commons.cache_info().currsize == 0


def test_uploaded_image_is_decoded_and_reencoded(tmp_path):
    source = BytesIO()
    Image.new("RGBA", (30, 40), "red").save(source, format="PNG")
    target = tmp_path / "photo.jpg"
    save_image(source.getvalue(), target)
    with Image.open(target) as decoded:
        assert decoded.mode == "RGB"
        assert decoded.size == (30, 40)
    with pytest.raises(OSError):
        save_image(b"not an image", target)


BUSY = {"error": {"code": "cirrussearch-too-busy-error"}}


@pytest.fixture
def searches(monkeypatch):
    calls = []
    replies = []
    sleeps = []

    def request(url, *, params, **kwargs):
        calls.append((url, params))
        reply = replies.pop(0)
        if isinstance(reply, httpx.Response):
            return reply
        return httpx.Response(200, json=reply, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "get", request)
    monkeypatch.setattr(media.time, "sleep", sleeps.append)
    search_commons.cache_clear()
    media.openverse_ids.cache_clear()
    yield calls, replies, sleeps
    search_commons.cache_clear()
    media.openverse_ids.cache_clear()


def test_busy_search_recovers_before_contacting_backup(searches):
    calls, replies, sleeps = searches
    replies.extend([BUSY, {"query": {"pages": {"1": {"title": "Forest"}}}}])
    assert search_commons("trees") == [{"title": "Forest"}]
    assert search_commons("trees") == [{"title": "Forest"}]
    assert sleeps == [2]
    assert len(calls) == 2 and calls[0] == calls[1]
    assert calls[0][0] == media.COMMONS_API


def test_busy_search_uses_index_ids_and_verifies_real_file_metadata(searches, tmp_path, monkeypatch):
    calls, replies, sleeps = searches

    def indexed(page_id, host="commons.wikimedia.org"):
        return {"source": "wikimedia", "license": "cc0", "url": "https://example.org/untrusted.jpg",
                "foreign_landing_url": f"https://{host}/w/index.php?curid={page_id}"}

    def file(number, artist="Example artist", license_name="CC BY 4.0"):
        return {"ns": 6, "title": f"File:Forest {number}.jpg", "imageinfo": [{
            "width": 1280, "height": 720, "thumburl": f"https://upload.wikimedia.org/{number}.jpg",
            "descriptionurl": f"https://commons.wikimedia.org/wiki/File:Forest_{number}.jpg",
            "extmetadata": {"Artist": {"value": artist}, "LicenseShortName": {"value": license_name},
                            "LicenseUrl": {"value": "https://creativecommons.org/licenses/by/4.0/"}}}]}

    hits = [indexed(2, "wrong.invalid"), indexed("3%7C9"), dict(indexed(4), mature=True),
            indexed(5), indexed(6), indexed(7), indexed(8), indexed(8)]
    pages = {"8": file(8), "7": file(7), "6": file(6, "{{{1}}}"), "5": file(5, license_name="CC BY-SA 4.0")}
    replies.extend([BUSY, BUSY, {"results": hits}, {"query": {"pages": pages}}])
    source = BytesIO()
    Image.new("RGB", (800, 600), "#654321").save(source, "JPEG")
    downloads = []

    def download(request):
        downloads.append(str(request.url))
        return httpx.Response(200, content=source.getvalue())

    client = httpx.Client(transport=httpx.MockTransport(download))
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    used = {"File:Forest 7.jpg"}
    result = commons_visual("forest trail", tmp_path / "frame.jpg", used)
    assert sleeps == [2]
    assert calls[2][0] == media.OPENVERSE_API and calls[2][1]["q"] == "forest trail"
    assert calls[3][0] == media.COMMONS_API and calls[3][1]["pageids"] == "5|6|7|8"
    assert "generator" not in calls[3][1]
    assert downloads == ["https://upload.wikimedia.org/8.jpg"]
    assert result.path.is_file() and result.creator == "Example artist"
    assert result.license == "CC BY 4.0" and result.source_url.endswith("Forest_8.jpg")
    assert search_commons.cache_info().currsize == 0


def test_backup_failure_continues_to_broader_search(searches):
    calls, replies, _ = searches
    error = httpx.Response(429, request=httpx.Request("GET", media.OPENVERSE_API))
    replies.extend([BUSY, BUSY, error, {"query": {"pages": {"1": {"title": "Trees"}}}}])
    assert list(media.search_results(["trees in sunshine", "trees"])) == [{"title": "Trees"}]
    assert len(calls) == 4 and calls[-1][1]["gsrsearch"] == "trees filetype:bitmap"
    assert media.openverse_ids.cache_info().currsize == 0


def test_exhausted_search_is_bounded_and_actionable(searches, tmp_path):
    calls, replies, sleeps = searches
    replies.extend([BUSY, BUSY, {"results": []}, BUSY, BUSY])
    with pytest.raises(ValueError, match="Wikimedia Commons search is busy.*upload"):
        commons_visual("forest trail", tmp_path / "frame.jpg", set())
    assert len(calls) == 5 and sleeps == [2, 2]
    assert search_commons.cache_info().currsize == 0


@pytest.mark.parametrize("status", [200, 429, 503])
def test_explicit_cooldown_does_not_trigger_more_requests(searches, tmp_path, status):
    calls, replies, sleeps = searches
    replies.append(httpx.Response(status, json=BUSY, headers={"Retry-After": "60"},
                                  request=httpx.Request("GET", media.COMMONS_API)))
    with pytest.raises(ValueError, match="Wikimedia Commons"):
        commons_visual("forest trail", tmp_path / "frame.jpg", set())
    assert len(calls) == 1 and not sleeps
