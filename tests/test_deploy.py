import shutil

import pytest

from scripts.deploy import REQUIRED, ROOT, validate_files


@pytest.mark.parametrize("missing", ["storycut/speech.py", "storycut/models.py", "assets/resize-embed.js"])
def test_incomplete_upload_is_caught_before_deployment(tmp_path, missing):
    for name in REQUIRED:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
    validate_files(tmp_path)
    (tmp_path / missing).unlink()
    with pytest.raises(SystemExit, match=missing):
        validate_files(tmp_path)
