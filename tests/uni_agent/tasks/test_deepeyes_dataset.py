import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from omegaconf import OmegaConf
from PIL import Image

from examples.deepeyes.dataset import DeepEyesDataset
from uni_agent.agents.deepeyes.agent import image_data_url
from uni_agent.agents.deepeyes.tool import coerce_image, png_bytes

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def _load_example(tmp_path, content, images):
    row = {
        "prompt": [{"role": "user", "content": content}],
        "images": images,
        "reward_model": {"ground_truth": "red"},
    }
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.Table.from_pylist([row]), path)
    dataset = DeepEyesDataset(data_files=str(path), tokenizer=None, config=OmegaConf.create({}))
    return dataset[0]


@pytest.mark.parametrize("field", ["image", "bytes"])
def test_parquet_preserves_text_and_inline_images_before_column_image(tmp_path, field):
    text = {"type": "text", "text": "Which color comes first?"}
    content = [
        text,
        {"type": "image", field: png_bytes(Image.new("RGB", (32, 32), "red"))},
        {"type": "image_url", "image_url": {"url": image_data_url(Image.new("RGB", (32, 32), "blue"))}},
        {"type": "image"},
    ]
    sample = _load_example(tmp_path, content, [png_bytes(Image.new("RGB", (32, 32), "white"))])

    parts = sample["raw_prompt"][0]["content"]
    assert parts[0] == text
    assert sample["tools_kwargs"]["task"]["question"] == text["text"]
    colors = [coerce_image(part, timeout=1).getpixel((0, 0)) for part in parts[1:]]
    assert colors == [(255, 0, 0), (0, 0, 255), (255, 255, 255)]


def test_parquet_path_is_used_when_image_bytes_are_null(tmp_path):
    path = tmp_path / "source.png"
    Image.new("RGB", (32, 32), "red").save(path)
    sample = _load_example(tmp_path, "<image>Which color?", [{"bytes": None, "path": str(path)}])

    image, text = sample["raw_prompt"][0]["content"]
    assert coerce_image(image, timeout=1).getpixel((0, 0)) == (255, 0, 0)
    assert text["text"] == "Which color?"


def test_parquet_missing_column_image_still_fails(tmp_path):
    with pytest.raises(ValueError, match="image content-part count exceeds"):
        _load_example(tmp_path, [{"type": "image", "bytes": None}], [])
