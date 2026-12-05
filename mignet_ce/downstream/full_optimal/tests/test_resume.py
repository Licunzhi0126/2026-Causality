from mignet_ce.downstream.full_optimal.contracts import check_completed, seal


def test_resume_requires_matching_task_and_artifacts(tmp_path):
    artifact = tmp_path / "checkpoint"
    artifact.write_bytes(b"original")
    seal(tmp_path, "key", {"run": "done"}, ["checkpoint"])
    assert check_completed(tmp_path, "key") == {"run": "done"}
    assert check_completed(tmp_path, "other") is None
    artifact.write_bytes(b"changed")
    assert check_completed(tmp_path, "key") is None
