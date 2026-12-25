from pathlib import Path

from memoir.data.index import build_causal_index


def test_index_uses_only_even_anchors(fake_triplet_root: Path) -> None:
    samples = build_causal_index(
        fake_triplet_root,
        fake_triplet_root / "tri_trainlist.txt",
    )
    sample = next(
        item
        for item in samples
        if item.video_id == "vid_0000" and item.sequence_index == 8
    )
    assert sample.history_sequence_indices == (0, 2, 4, 6, 8)
    assert sample.target_sequence_index == 8
    assert sample.time_offsets[-5:] == (-9, -7, -5, -3, -1)


def test_index_rejects_a_missing_triplet(fake_triplet_root: Path) -> None:
    list_path = fake_triplet_root / "tri_trainlist.txt"
    lines = list_path.read_text(encoding="utf-8").splitlines()
    list_path.write_text(
        "\n".join(line for line in lines if line != "vid_0000/0007") + "\n",
        encoding="utf-8",
    )
    try:
        build_causal_index(fake_triplet_root, list_path)
    except ValueError as error:
        assert "contiguous" in str(error)
    else:
        raise AssertionError("missing triplet was accepted")
