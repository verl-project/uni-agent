"""Activate the local OfficeBench tool package after the Jiuwenswarm gateway is ready."""

import json
import subprocess
from pathlib import Path

from jiuwenswarm.common.utils import get_user_workspace_dir


def main() -> None:
    package_id = "officebench"
    app_dir = Path(__file__).resolve().parent
    manifest = app_dir / "harness_config.yaml"
    catalog = subprocess.check_output(["/usr/bin/python3", str(app_dir / "dispatch.py"), "--describe"])
    json.loads(catalog)
    (app_dir / "catalog.json").write_bytes(catalog)
    registry = get_user_workspace_dir() / "auto-harness" / "harness-packages.json"
    data = json.loads(registry.read_text()) if registry.is_file() else {}
    packages = [entry for entry in data.get("packages", []) if entry["id"] != package_id]
    packages.append({"id": package_id, "config_path": str(manifest)})
    data["packages"] = packages
    active = data.setdefault("active_package_ids", [])
    if package_id not in active:
        active.append(package_id)
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
