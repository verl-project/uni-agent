const assert = require("node:assert/strict");
const {spawn} = require("node:child_process");
const {once} = require("node:events");
const fs = require("node:fs/promises");
const os = require("node:os");
const path = require("node:path");
const test = require("node:test");
const driver = require.resolve("../../../examples/blackbox_recipes/cline_swe_task/gui.cjs");
const {waitForCompletion} = require(driver);

const done = {type: "ask", ask: "completion_result", partial: false};

async function fixture(t, messages) {
    const root = await fs.mkdtemp(path.join(os.tmpdir(), "cline-test-"));
    t.after(() => fs.rm(root, {recursive: true, force: true}));
    await fs.mkdir(path.join(root, "task"));
    const write = rows => fs.writeFile(path.join(root, "task/ui_messages.json"), JSON.stringify(rows));
    await write(messages);
    return {root, write};
}

test("shell fallback leaves command exit unknown even after completion", async t => {
    const {root} = await fixture(t, [
        {type: "say", say: "completion_result"},
        {type: "ask", ask: "command"},
        {type: "say", say: "shell_integration_warning"},
        done,
    ]);
    assert.deepEqual(await waitForCompletion(null, AbortSignal.timeout(2000), root),
        {task_id: "task", end_reason: "command_exit_unknown"});
});

for (const [ask, label] of [["browser_action_launch", "Approve"], ["command", "Run Command"], ["tool", "Save"]]) {
    test("approves " + ask + " and waits for final completion", async t => {
        const {root, write} = await fixture(t, [{type: "ask", ask, ts: 1}]);
        const frame = {
            getByRole(role, {name}) {
                assert.equal(role, "button");
                assert.match(label, name);
                return {isVisible: () => true, isEnabled: () => true, click: () => write([done])};
            },
        };
        assert.deepEqual(await waitForCompletion(frame, AbortSignal.timeout(2000), root), {task_id: "task"});
    });
}

test("SIGTERM stops file polling and reports timeout before escalation", {timeout: 4800}, async t => {
    const {root} = await fixture(t, [{...done, partial: true}]);
    const child = spawn(process.execPath, ["-e", `
        const {runWithWatchdog, waitForCompletion} = require(process.argv[1]);
        runWithWatchdog(signal => waitForCompletion(null, signal, process.argv[2]));
        console.log("ready");
    `, driver, root]);
    t.after(() => child.kill("SIGKILL"));
    const exited = once(child, "exit");
    await once(child.stdout, "data");
    child.kill("SIGTERM");
    assert.deepEqual(await exited, [124, null]);
});
