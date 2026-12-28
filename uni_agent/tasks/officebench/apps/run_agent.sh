#!/usr/bin/env bash

jiuwenswarm() {
    # The Gateway binds before it finishes applying the initial channel configuration.
    local startup_log="${JIUWENSWARM_DATA_DIR:-$HOME/.jiuwenswarm}/logs/startup.log"
    local wait_second
    for ((wait_second = 0; wait_second < 60; wait_second++)); do
        grep -Fq 'startup stage=channel_configuration_applied' "$startup_log" && break
        sleep 1
    done
    if ((wait_second == 60)); then
        echo "[error] Gateway channel initialization did not finish" >&2
        tail -20 "$startup_log" >&2
        return 3
    fi
    echo "[ok] Gateway channel initialization complete" >&2

    # The server clears legacy Harness activation during startup.
    /opt/jiuwenswarm/bin/python3.12 -P /apps/jiuwenswarm/register.py || return

    /opt/jiuwenswarm/bin/python3.12 -P /apps/jiuwenswarm/cli_diagnostics.py "$@"
}

source /opt/jiuwenswarm/bin/run_agent.sh
