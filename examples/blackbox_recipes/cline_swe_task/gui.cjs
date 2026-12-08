// Browser driver for Cline 3.32.7 running in a private code-server window.
const {spawn} = require("node:child_process");
const fs = require("node:fs/promises");
const path = require("node:path");
const {setTimeout: delay} = require("node:timers/promises");
const chromium = require("@sparticuz/chromium");
const playwright = require("playwright-core");

const profile = process.env.TMPDIR;
const data = path.join(profile, "data");
const tasks = path.join(data, "User/globalStorage/saoudrizwan.claude-dev/tasks");

async function startEditor() {
    const extensions = path.join(profile, "extensions");
    await fs.mkdir(extensions);
    for (const name of await fs.readdir(path.join(__dirname, "extensions"))) {
        await fs.symlink(path.join(__dirname, "extensions", name), path.join(extensions, name));
    }
    await fs.mkdir(path.join(data, "User"), {recursive: true});
    await fs.writeFile(path.join(data, "User/settings.json"), JSON.stringify({
        "security.workspace.trust.enabled": false,
        "workbench.startupEditor": "none",
        "extensions.autoUpdate": false,
        "telemetry.telemetryLevel": "off",
    }));
    const child = spawn(path.join(__dirname, "editor/bin/code-server"), [
        "--bind-addr", "127.0.0.1:0", "--auth", "none", "--disable-telemetry",
        "--disable-update-check", "--user-data-dir", data, "--extensions-dir", extensions,
        process.cwd(),
    ], {stdio: ["ignore", "pipe", "inherit"]});
    const ready = new Promise((resolve, reject) => {
        let log = "";
        child.stdout.on("data", chunk => {
            log = (log + chunk).slice(-4096);
            const url = log.match(/HTTP server listening on (http:\/\/127\.0\.0\.1:\d+)/);
            if (url) resolve(url[1]);
        });
        child.once("error", reject);
        child.once("exit", code => reject(new Error("Editor exited with code " + code)));
    });
    return {child, ready};
}

async function openCline(page, url) {
    page.setDefaultTimeout(30_000);
    await page.goto(url + "/?folder=" + encodeURIComponent(process.cwd()));
    await page.getByRole("tab", {name: /^Cline\b/i}).click();
    for (let i = 0; i < 300; i++) {
        for (const frame of page.frames()) {
            const start = frame.getByText("Use your own API key", {exact: true});
            if (await start.isVisible()) {
                await start.click();
                return frame;
            }
        }
        await delay(200);
    }
    throw new Error("Cline onboarding did not open");
}

async function submit(frame, prompt) {
    // Each form edit sends a complete configuration. Wait for Cline's state
    // acknowledgement before issuing another edit to avoid overwriting it.
    await frame.evaluate(() => {
        window.addEventListener("message", event => {
            const json = event.data?.grpc_response?.message?.stateJson;
            if (json) window.clineDriverConfig = JSON.parse(json).apiConfiguration;
        });
    });
    await frame.getByTestId("provider-selector-input").click();
    await frame.getByTestId("provider-option-openai").click();
    for (const [placeholder, key, value] of [
        ["Enter base URL...", "openAiBaseUrl", process.env.OPENAI_BASE_URL],
        ["Enter API Key...", "openAiApiKey", process.env.OPENAI_API_KEY],
        ["Enter Model ID...", "actModeOpenAiModelId", process.env.OPENAI_MODEL],
    ]) {
        // VS Code text fields wrap their editable input in an open shadow root.
        await frame.locator("input").and(frame.getByPlaceholder(placeholder, {exact: true})).fill(value);
        await frame.waitForFunction(([k, v]) => window.clineDriverConfig?.[k] === v, [key, value]);
    }
    await frame.getByText("Let's go!", {exact: true}).click();
    const act = frame.getByRole("switch", {name: "Act", exact: true});
    if (await act.getAttribute("aria-checked") !== "true") await act.click();
    await frame.getByTestId("chat-input").fill(prompt);
    await frame.getByTestId("send-button").click();
}

async function waitForCompletion(frame) {
    let taskId;
    let approved;
    for (;;) {
        // Each run owns a fresh editor profile and submits exactly one task.
        const entries = await fs.readdir(tasks).catch(error => {
            if (error.code === "ENOENT") return [];
            throw error;
        });
        if (entries.length > 1) throw new Error("Multiple tasks in isolated Cline profile");
        if (entries.length) {
            taskId ??= entries[0];
            if (entries[0] !== taskId) throw new Error("Active Cline task changed");
            let messages;
            try {
                messages = JSON.parse(await fs.readFile(path.join(tasks, taskId, "ui_messages.json"), "utf8"));
            } catch (error) {
                if (error.code !== "ENOENT" && !(error instanceof SyntaxError)) throw error;
            }
            const last = messages?.at(-1);
            if (last?.type === "ask" && !last.partial) {
                if (last.ask === "completion_result") return taskId;
                if (["api_req_failed", "followup", "mistake_limit_reached"].includes(last.ask)) {
                    throw new Error("Cline stopped at " + last.ask);
                }
                if (["tool", "command", "auto_approval_max_req_reached"].includes(last.ask) && approved !== last.ts) {
                    const button = frame.getByRole("button", {name: /^(Approve|Save|Run Command|Proceed)$/});
                    if (await button.isVisible() && await button.isEnabled()) {
                        await button.click();
                        approved = last.ts;
                    }
                }
            }
        }
        await delay(250);
    }
}

async function main() {
    const prompt = await fs.readFile(process.argv[2], "utf8");
    const editor = await startEditor();
    let browser;
    try {
        const url = await editor.ready;
        browser = await playwright.chromium.launch({
            executablePath: await chromium.executablePath(),
            args: ["--disable-gpu", "--no-zygote"],
            env: {...process.env, LD_LIBRARY_PATH: path.join(__dirname, "lib")},
            headless: true,
        });
        const context = await browser.newContext();
        // Cline uses the integrated terminal's clipboard fallback for silent commands.
        await context.grantPermissions(["clipboard-read", "clipboard-write"], {origin: url});
        const page = await context.newPage();
        const frame = await openCline(page, url);
        await submit(frame, prompt);
        const taskId = await waitForCompletion(frame);
        console.log(JSON.stringify({task_id: taskId}));
    } finally {
        try {
            if (browser) await browser.close();
        } finally {
            editor.child.kill("SIGTERM");
        }
    }
}

main().catch(error => {
    // Locator errors can include input values, including the session API key.
    const key = process.env.OPENAI_API_KEY;
    const message = String(error.message);
    console.error(key ? message.replaceAll(key, "[redacted]") : message);
    process.exitCode = 1;
});
