from loc3d.identity import artifact_root, identity_record, project_name, project_slug


def test_default_artifact_root(monkeypatch, tmp_path):
    monkeypatch.setenv("LOC3D_WORK_ROOT", str(tmp_path))
    monkeypatch.delenv("LOC3D_ARTIFACT_ROOT", raising=False)
    assert project_name() == "LOC3D"
    assert project_slug() == "loc3d"
    assert identity_record() == {
        "project_name": "LOC3D", "project_slug": "loc3d", "artifact_root": str(tmp_path / "loc3d"),
    }


def test_explicit_artifact_root_wins(monkeypatch, tmp_path):
    monkeypatch.setenv("LOC3D_ARTIFACT_ROOT", str(tmp_path / "fixed"))
    assert artifact_root() == tmp_path / "fixed"
