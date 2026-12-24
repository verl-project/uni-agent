# Tool and Toolbox

A Tool is one model-visible action. It defines an OpenAI-compatible function schema and executes that action through a `SandboxBackend`. A Toolbox binds multiple Tool instances to one sandbox and keeps stateful tools alive across agent turns.

Tools run on the host side. Commands and file operations cross the Sandbox data plane; Tool code does not enter the task image.

!!! note "White-box agents only"
    Tool and Toolbox are part of the white-box Agent stack, where Uni-Agent owns the interaction loop and exposes explicit Tool schemas to the model. Black-box Agent Harnesses, such as Claude Code, own their own loop and built-in tools inside the Sandbox, so they do not use this module.

## Tool Contract

A Tool declares:

- `name`: model-facing function name.
- `description`: description shown to the model.
- `args_model`: Pydantic model for call arguments.
- `config_model`: optional Pydantic model for construction settings.
- `run()`: async implementation returning `ToolResult`.
- `start()` and `close()`: optional lifecycle hooks for stateful resources.

## Tool results

A `ToolResult` has three fields.

- `content` is an ordered list of `TextContent` and `ImageContent` parts. Tools can interleave text and images or return either alone.
- `status` is `ok`, `format_error`, `error`, or `timeout`. The Agent uses it to track failures and timeouts.
- `info` is a dictionary for tool metadata, such as crop coordinates or success flags. Only `content` goes into the model conversation.

```python
from uni_agent.tools import ImageContent, TextContent, ToolResult

def compare_images(before_png: bytes, after_png: bytes) -> ToolResult:
    return ToolResult(
        content=[
            TextContent("Before"),
            ImageContent(before_png),
            TextContent("After"),
            ImageContent(after_png),
        ],
        info={"image_count": 2},
    )
```

Pass a string to `TextContent` and non-empty encoded file bytes to `ImageContent`. The default MIME type is `image/png`. For JPEG, use `ImageContent(jpeg_bytes, mime_type="image/jpeg")`. The [Agent](agent.md#white-box-agent) formats the observation and the chat client serializes it.

`ToolResult` checks the parts at construction and makes shallow copies of the supplied content sequence and metadata dictionary. You can reuse the original containers without changing the result.

For text-only results, use `ToolResult.from_text("done")`. The read-only `result.text` concatenates the text parts in order and returns `None` when there are none. `str(result)` returns an empty string in that case. Use `result.content` when you need to preserve images and their position among the text parts.

### Migrating custom tools and agents

- `ToolResult` now takes keyword-only arguments. Replace `ToolResult(text="done")` or `ToolResult("done")` with `ToolResult.from_text("done")`. Pass status and metadata through to the factory when needed, as in `ToolResult.from_text("partial output", status="timeout", info={"elapsed": 30})`.
- Replace `result.to_observation()` with your Agent's formatting of `result.content`. To keep ReAct's formatting, use `format_observation(result)` from `uni_agent.agents.react.agent`, then call `await serialize_tool_content(parts)` from `uni_agent.agents.react.model` when appending the message.
- DeepEyes now returns `ToolResult` in place of `ImageZoomInResult`. Read crop metadata from `result.info` and image bytes from each `ImageContent.data` in `result.content`. To get a PIL image, use `Image.open(io.BytesIO(part.data))`.

## Build a Toolbox

Tool specs are configuration dictionaries. The `name` selects a registry entry; remaining fields are validated by that Tool's `config_model`.

```python
from uni_agent.tools import Toolbox

toolbox = Toolbox.from_specs(
    [
        {
            "name": "stateful_shell",
            "command_timeout": 120,
            "env_vars": {"PAGER": "cat"},
        },
        {"name": "str_replace_editor"},
        {"name": "submit"},
    ],
    sandbox=sandbox,
)
```

Enter the Toolbox before the agent loop:

```python
async with toolbox.entered(retry=3, timeout=60):
    schemas = toolbox.schemas()
    result = await toolbox.call(
        "shell",
        {"command": "python --version"},
    )
```

The Toolbox starts every Tool, dispatches calls by model-facing name, and closes all Tool instances on exit. Close failures are isolated so one Tool cannot prevent the others from releasing resources.

## Registry Name vs. Model Name

The configuration registry key may differ from the function name shown to the model.

The built-in shell is configured as:

```yaml
- name: stateful_shell
```

but appears in the model schema as:

```text
shell
```

This separation allows implementation names to remain stable while presenting concise function names to the model.

## Stateful Tools

Tool state belongs to the Tool instance, not the Sandbox:

- `stateful_shell` owns a persistent tmux channel, so cwd, exports, and background jobs survive between calls.
- `str_replace_editor` owns host-side edit history while files live in the Sandbox.
  For remote sandboxes with high per-exec RTT (such as `GKEAgentSandbox`), you can opt into 1-RTT remote execution via the tool spec:
  `{"name": "str_replace_editor", "enable_remote_execution": True}`.
  When enabled, `start()` uploads a stdlib helper once and verifies `python3`; images without `python3` fall back to the default host multi-RTT path at startup, and encoded payloads larger than 48 KiB route to the host path before running any remote command.
  Remote single-link replacements atomically publish a new inode preserving mode and ownership (POSIX ACLs and xattrs are not preserved); hard-linked files and writable files in non-writable directories are updated in place.
- `submit` and `finish` are stateless control tools.

All Tool instances in one Toolbox share the same Sandbox filesystem.

## Error Semantics

Use the exception type that matches the failure:

- Raise `ToolCallFormatError` for malformed names or arguments.
- Raise `ToolError` for expected runtime failures that the model can correct.
- Return `ToolResult(status="timeout")` when the Tool handles a timeout.
- Let unexpected exceptions propagate; they represent implementation or infrastructure failures.

`Toolbox.call()` converts format and expected runtime errors into observations. It intentionally does not hide unexpected exceptions.

## Custom Tool

Define argument and optional construction models:

```python
from pydantic import BaseModel, Field

from uni_agent.tools.base import Tool, ToolResult, register_tool


class ReadTextArgs(BaseModel):
    path: str = Field(description="Absolute file path")


@register_tool("read_text")
class ReadTextTool(Tool):
    description = "Read a UTF-8 text file."
    args_model = ReadTextArgs

    async def run(
        self,
        args: dict,
        *,
        timeout: float | None = None,
    ) -> ToolResult:
        data = await self.sandbox.read_file(args["path"])
        return ToolResult.from_text(data.decode("utf-8"))
```

Make sure the module is imported before `get_tool()` is called. Built-in tools are imported for registration from `uni_agent.tools.__init__`.

## GUI Tools

The `gui_*` tools drive an X11 desktop inside the Sandbox. Each runs `xdotool` (input) or ImageMagick `import` (screenshot) through `sandbox.exec` with `DISPLAY` set, so the Sandbox image needs an X server and those two binaries. [`examples/gui`](https://github.com/verl-project/uni-agent/tree/main/examples/gui) has a minimal image.

| Registry key | Model-facing name | Arguments |
| --- | --- | --- |
| `gui_screenshot` | `screenshot` | none |
| `gui_click` | `click` | `x`, `y`, `button` (`left`/`middle`/`right`), `double` |
| `gui_type` | `type_text` | `text` |
| `gui_key` | `press_key` | `keys` (xdotool syntax, for example `ctrl+a Return`) |
| `gui_scroll` | `scroll` | `x`, `y`, `direction` (`up`/`down`), `amount` |

By default, each action returns a text description followed by an `ImageContent` part containing the screenshot as PNG bytes. Set `screenshot_after_action: false` to get just the description. The explicit `screenshot` tool always captures the screen. Configure each tool in its spec.

```yaml
tools:
  - name: gui_screenshot
    display: ":0"
  - name: gui_click
    display: ":0"
    coordinate_space: relative_1000
    screenshot_after_action: true
    settle_seconds: 0.5
```

- `display`: X display the desktop runs on. When the tools are used by the `gui` Task, the Task display is copied into any `gui_*` spec that omits it, and a conflicting value is rejected.
- `coordinate_space`: `pixel` (default) or `relative_1000`. Models that ground on a normalized grid, such as the Qwen-VL family, emit coordinates from 0 to 1000 over the screenshot; `relative_1000` converts them to screen pixels and says so in the Tool description. The screenshot itself is never rescaled.
- `screenshot_after_action` and `settle_seconds`: whether to attach a screenshot after each action, and how long to wait for the UI to redraw first.

A command that exceeds its timeout returns `status="timeout"`, so the ReAct timeout budget applies. Other command failures return `status="error"` with the command's stderr.

## Implementation Rules

- Depend on `SandboxBackend`, not provider-specific classes.
- Do not start or stop the Sandbox from a Tool.
- Put call arguments in `args_model` and construction settings in `config_model`.
- Use `ToolError` only for failures the model should see and recover from.
- Release channels, subprocesses, and temporary state in `close()`.
- Keep observations concise and non-interactive.
- Use the registry key in YAML and the model-facing Tool name in calls.
