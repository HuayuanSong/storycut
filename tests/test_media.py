from io import BytesIO

import httpx
import pytest
from PIL import Image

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
