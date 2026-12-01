"""Verify publication routing without using credentials or an external service."""
import json
from unittest.mock import Mock

from novel_tokens import release


def test_root_readme_is_not_a_checkpoint_name(tmp_path, monkeypatch):
    (tmp_path/"README.md").write_text("# Root study", encoding="utf-8")
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "STORE", tmp_path)
    monkeypatch.setattr(release.subprocess, "run", Mock(return_value=Mock(returncode=0)))
    replies = {"branch": "main", "rev-parse": "snapshot", "ls-files": "README.md"}
    monkeypatch.setattr(release, "git", lambda command,*args: replies[command])
    hub = Mock()
    monkeypatch.setattr(release, "HfApi", lambda: hub)
    release.mirror("test release")
    assert hub.create_commit.call_count == 1
    assert hub.create_commit.call_args.kwargs["repo_id"] == release.HF_REPO
    assert json.loads((tmp_path/"mirror.json").read_text())["head"] == "snapshot"
