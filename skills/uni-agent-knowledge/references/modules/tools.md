# Tools and Toolbox: argument validation, dispatch, and side effects

Checked against `be7acb0039dc4302ceb19c1c04cf3c085641d76a`. Paths are relative to the repository. Use this guide when tool arguments are rejected, a tool reports success but produces unexpected output, or persistent state or startup cleanup matters.

| Interface | Responsibility |
| --- | --- |
| `Tool` | One tool's schema, argument model, and run/start/close methods |
| `register_tool` / `get_tool` | Resolve a registered name and bind a SandboxBackend |
| `Toolbox.from_specs` | Construct tool instances from names and kwargs |
| `Toolbox.call` | Find a tool, parse and validate arguments, and dispatch execution |
| `ToolResult` | Carry the tool result and model-visible observation |

See [tools/base.py](../../../../uni_agent/tools/base.py) for these definitions. The Toolbox holds instances, so stateful tools can retain state across calls.

## Trace one call

```text
tool specs -> Toolbox.from_specs -> get_tool -> Tool(sandbox, **kwargs)
Toolbox.schemas -> model
model tool call -> Toolbox.call -> parse/validate arguments -> Tool.run
  -> SandboxBackend commands or file operations -> ToolResult -> observation
```

`call` parses the arguments first. When a tool supplies an `args_model`, `_validate_arguments` rejects unknown fields and checks both the Pydantic model and the public JSON Schema. Without an argument model it passes the parsed dictionary through. Do not assume every tool performs all three checks.

`ToolCallFormatError` becomes `status="format_error"`; `ToolError` becomes `status="error"`. An unexpected exception is logged and re-raised. First establish whether the model supplied invalid arguments or a valid call failed during execution.

## Implementation and lifecycle

- [react/agent.py](../../../../uni_agent/agents/react/agent.py): `ReActAgent` constructs the Toolbox and consumes model tool calls.
- [edit_file.py](../../../../uni_agent/tools/edit_file.py): `EditFileTool` implements view, create, str_replace, insert, and undo_edit. Trace `_read`, `_str_replace`, `_insert`, and `_undo_edit` for file content and undo history.
- [shell.py](../../../../uni_agent/tools/shell.py): inspect the concrete shell tool for command session state and timeout handling.

`async with toolbox` starts tools and closes already-started tools if startup fails. It also closes them on normal exit. Calling `start()` directly has different retry semantics from entering the context manager. `close()` tolerates cleanup errors on individual tools; a clean exit does not establish that every external resource was released.

## Common interpretation errors

- The registry key can differ from the model-visible name: in the registry example, `stateful_shell` is exposed as `shell`.
- A successful ToolResult indicates that the execution branch reported success. Inspect the actual file or command side effect. A view/observation, persisted file, and undo history are distinct.
- A third-party harness may bypass this Toolbox. Verify the Agent's call path before attributing behavior based on a matching tool name.
- Providers that satisfy the same SandboxBackend protocol may implement command execution and file transport differently.

## Verify a change

1. Identify the registry key, model-visible tool name, public schema, and concrete Tool class.
2. Invoke the real `Toolbox.call` to check argument validation and dispatch; determine whether the tool's run method was reached.
3. For a file edit, compare raw bytes before the edit, after it, and after undo. Display text is insufficient.
4. Use [test_edit_file_arguments.py](../../../../tests/uni_agent/tools/test_edit_file_arguments.py) for argument boundaries and [test_toolbox_call_errors.py](../../../../tests/uni_agent/tools/test_toolbox_call_errors.py) for error boundaries.
5. Read [tool-and-toolbox.md](../../../../docs/source/concepts/tool-and-toolbox.md) for the concepts; validate the change against the current implementation and actual provider.
