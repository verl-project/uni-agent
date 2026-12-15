import os
import subprocess

import pytest

from uni_agent.tasks.swe_rebench import reward


@pytest.mark.cpu
@pytest.mark.level0
@pytest.mark.parametrize(
    ("collision", "official_passes"),
    [(True, False), (False, False), (False, True)],
    ids=["existing-file", "failing-test", "passing-test"],
)
def test_swe_rebench_only_scores_applied_tests(tmp_path, collision, official_passes):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    if collision:
        # Same pytest node ID as the official test, but a different assertion.
        (tmp_path / "test_fix.py").write_text("def test_fix():\n    assert True\n")

    patch = f"""diff --git a/test_fix.py b/test_fix.py
new file mode 100644
--- /dev/null
+++ b/test_fix.py
@@ -0,0 +1,2 @@
+def test_fix():
+    assert {official_passes}
"""
    instance = {
        "instance_id": "example__project-1",
        "repo": "example/project",
        "test_patch": patch,
        "log_parser": "parse_log_pytest",
        "FAIL_TO_PASS": ["test_fix.py::test_fix"],
        "PASS_TO_PASS": [],
    }
    commands = reward._make_eval_script_list(
        instance, {"test_cmd": "python -m pytest -rA --color=no"}, "testbed", "/testbed", "HEAD", patch
    )
    # Run the actual patch, markers and test command without the sandbox's conda setup.
    start = next(i for i, command in enumerate(commands) if command.startswith("git apply "))
    result = subprocess.run(
        ["bash", "-c", "set -uxo pipefail\n" + "\n".join(commands[start:])],
        cwd=tmp_path,
        env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    report = reward._get_eval_report(instance, result.stdout)
    assert report["resolved"] is (not collision and official_passes), result.stdout
    assert report["found_eval_status"] is (not collision)
    if collision:
        assert result.returncode != 0
        assert reward.START_TEST_OUTPUT not in result.stdout
