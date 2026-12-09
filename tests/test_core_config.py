from pathlib import Path

import pytest

from src.config import load_config


def test_training_presets() -> None:
    root = Path(__file__).resolve().parents[1]
    presets = {
        "baseline": "historical",
        "protocol_a": "a",
        "protocol_b": "b",
    }
    for name, protocol in presets.items():
        config = load_config(root / "configs" / f"{name}.yaml")
        assert config.protocol == protocol
        assert (root / config.split_csv).is_file()
    assert load_config().protocol == "b"


@pytest.mark.parametrize(
    ("source", "message"),
    [
        ("", "empty"),
        ("# Empty\n", "empty"),
        ("{}", "empty"),
        ("[1, 2]", "YAML mapping"),
        ("batch_size: true", "batch_size: expected int"),
        ("learning_rate: '0.01'", "learning_rate: expected float"),
        ("typo: 2", "typo"),
        ("batch_size: [", "invalid YAML"),
    ],
)
def test_invalid_training_config(tmp_path: Path, source: str, message: str) -> None:
    path = tmp_path / "invalid.yaml"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_config(path)
