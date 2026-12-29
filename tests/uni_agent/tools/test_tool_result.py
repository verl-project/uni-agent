"""The tool layer keeps content ordered and independent of any chat protocol."""

import pytest

from uni_agent.tools import ImageContent, TextContent, ToolContent, ToolResult

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_text_construction_and_access():
    result = ToolResult.from_text("partial", status="timeout", info={"elapsed": 3})
    assert result == ToolResult(content=[TextContent("partial")], status="timeout", info={"elapsed": 3})
    assert result.text == str(result) == "partial"
    assert ToolResult.from_text("").text == ""
    assert ToolResult().text is None
    with pytest.raises(AttributeError):
        result.text = "changed"  # type: ignore[misc]


def test_result_rejects_legacy_text_constructors():
    with pytest.raises(TypeError, match="text"):
        ToolResult(text="done")  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ToolResult("done")  # type: ignore[misc, arg-type]


def test_text_is_derived_from_ordered_content():
    image = ImageContent(b"private pixels")
    result = ToolResult(content=[image])
    assert result.text is None
    assert str(result) == ""
    result.content.extend([TextContent("before"), image, TextContent("after")])
    assert result.text == "beforeafter"
    assert "private pixels" not in repr(result)


def test_empty_results_do_not_share_content_or_metadata():
    result = ToolResult()
    result.content.append(TextContent("ok"))
    result.info["crop_size"] = (3, 4)
    assert ToolResult().content == []
    assert ToolResult().info == {}


def test_text_requires_a_string():
    with pytest.raises(TypeError, match="TextContent.text"):
        TextContent(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="TextContent.text"):
        ToolResult.from_text(b"done")  # type: ignore[arg-type]


@pytest.mark.parametrize("data", ["data:image/png;base64,YQ==", bytearray(b"a"), object()])
def test_image_requires_bytes(data):
    with pytest.raises(TypeError, match="ImageContent.data"):
        ImageContent(data)


def test_image_rejects_empty_data_and_non_string_mime_type():
    with pytest.raises(ValueError, match="ImageContent.data"):
        ImageContent(b"")
    with pytest.raises(TypeError, match="ImageContent.mime_type"):
        ImageContent(b"a", mime_type=None)  # type: ignore[arg-type]


@pytest.mark.parametrize("mime_type", ["", "png", "text/plain", "image/", "image/a b", "image/png;base64"])
def test_image_requires_an_image_mime_type(mime_type):
    with pytest.raises(ValueError, match="ImageContent.mime_type"):
        ImageContent(b"a", mime_type=mime_type)


@pytest.mark.parametrize("content", ["done", "", b"", bytearray(), {}, ["done"], [TextContent("ok"), object()]])
def test_result_rejects_invalid_content_at_construction(content):
    with pytest.raises(TypeError, match="content"):
        ToolResult(content=content)


def test_result_copies_input_containers_and_preserves_part_order():
    parts: tuple[ToolContent, ...] = (TextContent("before"), ImageContent(b"a", "image/svg+xml"), TextContent("after"))
    content = list(parts)
    info = {"image_count": 1}
    result = ToolResult(content=content, info=info)
    content.clear()
    info.clear()
    assert result.content == list(parts)
    assert result.info == {"image_count": 1}
    # The public field is a mutable list, but other sequences also work at runtime.
    assert ToolResult(content=parts).content == list(parts)  # type: ignore[arg-type]
