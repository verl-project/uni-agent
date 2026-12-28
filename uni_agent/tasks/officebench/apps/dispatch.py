"""Use the original OfficeBench registry and action entrypoints."""

import json
import os
import re
import shlex
import subprocess
import sys
from contextlib import redirect_stdout
from inspect import Parameter, signature

sys.path.insert(0, "/")
# Some OfficeBench dependencies print warnings while importing.
with redirect_stdout(sys.stderr):
    from apps import AVAILABLE_ACTIONS, AVAILABLE_APPS  # noqa: E402


INDEX_FIELDS = {"row_idx", "column_idx"}


def required_fields(module):
    return {
        name for name, parameter in signature(module.main).parameters.items()
        if parameter.default is Parameter.empty
    }


def action_demo(app, action, module):
    description, _, original_args = module.DEMO.partition("{")
    placeholders = dict(re.findall(r"'(\w+)':\s*(\[[A-Z_]+\])", original_args))
    parameters = {"action": action}
    for name, parameter in signature(module.main).parameters.items():
        if parameter.default is Parameter.empty:
            parameters[name] = 1 if name in INDEX_FIELDS else placeholders.get(name, f"[{name.upper()}]")
    return "\n".join([
        description.rstrip(),
        "<tool_call>",
        f"<function={app}>",
        *(f"<parameter={name}>\n{value}\n</parameter>" for name, value in parameters.items()),
        "</function>",
        "</tool_call>",
    ])


def tool_description(app, actions):
    action_fields = {action: required_fields(module) for action, module in actions.items()}
    fields = set.union(*action_fields.values())
    common_fields = set.intersection(*action_fields.values())
    input_params = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": list(actions)},
            **{
                name: {"type": "integer" if name in INDEX_FIELDS else "string"}
                for name in sorted(fields)
            },
        },
        "required": ["action", *sorted(common_fields)],
        "additionalProperties": False,
    }
    action_requirements = [
        {
            "if": {"properties": {"action": {"const": action}}},
            "then": {"required": sorted(required - common_fields)},
        }
        for action, required in action_fields.items()
        if required - common_fields
    ]
    if action_requirements:
        input_params["allOf"] = action_requirements
    return {
        "description": "\n\n".join([
            AVAILABLE_APPS[app].INTRO,
            *(action_demo(app, action, module) for action, module in actions.items()),
        ]),
        "input_params": input_params,
    }


def malformed_action(app, actions):
    return "\n\n".join([
        "Malformed action! You must follow the given action format! Try a different action.",
        "Choose one action from the list as the next step:",
        *(f"- {action_demo(app, action, module)}" for action, module in actions.items()),
    ])


def invoke_action(app, actions):
    args = json.load(sys.stdin)
    if not isinstance(args, dict) or args.pop("app", app) != app:
        return malformed_action(app, actions)

    action = args.pop("action", None)
    if not isinstance(action, str) or action not in actions:
        return malformed_action(app, actions)

    module = actions[action]
    if required_fields(module) != args.keys():
        return malformed_action(app, actions)

    for name, value in args.items():
        expected = int if name in INDEX_FIELDS else str
        if expected is int and isinstance(value, str):
            try:
                value = int(value)
            except ValueError:
                return malformed_action(app, actions)
            args[name] = value
        if type(value) is not expected:
            return malformed_action(app, actions)

    command = module.construct_action(os.getcwd(), args={"app": app, "action": action, **args})
    result = subprocess.run(shlex.split(command), capture_output=True, text=True)
    if result.returncode:
        raise SystemExit((result.stderr or result.stdout).strip() or f"Action exited with status {result.returncode}")
    return result.stdout.rsplit("OBSERVATION:", 1)[-1].strip()


def main() -> None:
    apps = {app: actions for app, actions in AVAILABLE_ACTIONS.items() if app not in {"shell", "llm"}}
    app = sys.argv[1]
    if app == "--describe":
        print(json.dumps({name: tool_description(name, actions) for name, actions in apps.items()}))
    elif app in apps:
        print(invoke_action(app, apps[app]))
    else:
        raise SystemExit(f"Unknown app {app!r}. Choose one of {', '.join(apps)}.")


if __name__ == "__main__":
    main()
