"""The tool layer keeps content ordered and independent of any chat protocol."""

import pytest

from uni_agent.tools import ImageContent, TextContent, ToolResult

pytestmark = [pytest.mark.cpu, pytest.mark.level0]


def test_text_construction_and_access():
    result = ToolResult.from_text("partial", status="timeout")
    assert result == ToolResult("partial", "timeout") == ToolResult(text="partial", status="timeout")
    assert result.content == [TextContent("partial")]
    assert result.text == str(result) == "partial"
    assert ToolResult(text="").text == ""
    assert ToolResult().text is None
    with pytest.raises(ValueError, match="either text or content"):
        ToolResult(text="first", content=[TextContent("second")])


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
