# GUI agent example

A minimal desktop for the `gui_*` tools (`screenshot`, `click`, `type_text`, `press_key`,
`scroll`) and the `gui` task. The image runs Xvfb with `xdotool` and ImageMagick; the
test app is a Tk window whose button writes a marker file.

```bash
docker build -t uni-agent-gui examples/gui
```

Task sample (`gui` task, ReAct agent, docker sandbox with the image above):

```python
{
    "name": "gui",
    "sandbox": {"provider": "docker", "image": "uni-agent-gui"},
    "agent": {"name": "react", "tools": [{"name": n, "coordinate_space": "relative_1000"} for n in
              ("gui_screenshot", "gui_click", "gui_type", "gui_key", "gui_scroll")] + [{"name": "finish"}]},
    "setup_command": (
        "nohup /opt/gui/start_desktop.sh sleep infinity >/tmp/xvfb.log 2>&1 & "
        'until xdpyinfo -display "$DISPLAY" >/dev/null 2>&1; do sleep 0.2; done; '
        "nohup python3 /opt/gui/button_app.py >/tmp/app.log 2>&1 </dev/null & sleep 3"
    ),
    "verify_command": "test -f /tmp/gui_button_clicked",
    "metadata": {"instruction": "Click the SUBMIT button."},
}
```

Use a vision-language endpoint and chat template that accept images in `tool` messages.
ReAct sends each screenshot as an `image_url` part on the original tool reply,
with the `tool_call_id` of the action that produced it.

## Tips

- **Coordinates.** Qwen-VL models answer on a 0-1000 grid, so use `coordinate_space: relative_1000`. Models that answer in screen pixels use the default `pixel`.
- **Prompt.** Small models may click without looking. Tell the model to take a screenshot first and to check the result before finishing.
- **Parallel episodes.** Each episode needs its own X server. Use a per-session Sandbox such as Docker; with the `local` provider every episode shares one display.
- **Training.** Screenshots that first appear mid-episode are handled by the [Gateway](../../docs/source/concepts/gateway-and-trajectories.md) when the model has a multimodal processor, so the same Task can run under RL rollouts with a vision-language policy.

## Run it against a model

`run_gui_task.py` runs the sample task above and exits `0` when the button was clicked.
The script's docstring shows how to serve `Qwen/Qwen3-VL-4B-Instruct` with vLLM.
The example uses `coordinate_space: relative_1000`.

```bash
python examples/gui/run_gui_task.py --provider docker --image uni-agent-gui
```

## Check the gateway path

`gateway_rollout_check.py` runs one episode through the real Gateway with an in-process vLLM engine
(needs a GPU and `vllm==0.23.0`; the docstring lists the rest) and audits the captured trajectory:
aligned response arrays, one 768-token block per screenshot, image pad tokens masked out, and every
screenshot listed in `multi_modal_data`.
