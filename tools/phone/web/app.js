"use strict";

const element = id => document.getElementById(id);
const size = () => Number(document.querySelector("#sizes input:checked").value);
const seconds = ms => (ms / 1000).toFixed(2) + " s";
function guidance(k) {
    return k === 18 ? "Keep this tab visible and the screen on. Use the same Wi-Fi as your computer." :
        "This can take several minutes. Keep the screen on and this tab visible. Stop if the phone gets hot.";
}
let jobs, checkTimeout, current, updateLending;

function message(text, failed = false) {
    element("message").textContent = text;
    element("message").classList.toggle("error", failed);
}

function choose() {
    const k = size();
    element("size").textContent = (jobs[k].bytes / 1048576).toFixed(2) + " MiB";
    element("start").textContent = k === 18 ? "Make a practice plot" : "Make a k" + k + " plot";
    element("choice").textContent = ({18: "Quick", 20: "Medium", 22: "Longer"})[k] + " check · k" + k;
    element("options").open = false;
    element("result").hidden = true;
    message(guidance(k));
}

function stop(text, failed = false) {
    const run = current;
    if (!run) return;
    current = null;
    updateLending?.();
    run.worker?.terminate();
    run.upload.abort();
    clearTimeout(run.uploadDeadline);
    clearInterval(run.clock);
    element("progress").hidden = true;
    element("sizes").disabled = false;
    element("start").hidden = false;
    element("stop").hidden = true;
    message(text, failed);
}

async function verify(run, {file, elapsed}) {
    run.worker.terminate();
    if (file.byteLength !== jobs[run.k].bytes) {
        stop("The file size differs from the computer’s plot. No file was sent. Reload and try again.", true);
        return;
    }
    element("stage").textContent = "Sending and checking";
    const sent = performance.now();
    run.checking = true;
    run.uploadDeadline = setTimeout(() => {
        if (current === run) stop("The computer took too long to reply. Check its test window and your Wi-Fi.", true);
    }, checkTimeout);
    try {
        const response = await fetch("verify/" + run.k, {
            method: "POST", signal: run.upload.signal, body: file,
            headers: {"Content-Type": "application/octet-stream", "X-Plot-Ms": String(Math.round(elapsed))}
        });
        if (!response.ok) {
            const reason = await response.text();
            if (current === run) stop(reason || "Open the current test link from the computer.", true);
            return;
        }
        const result = await response.json();
        if (current !== run) return;
        const checked = performance.now() - sent;
        stop("");
        element("summary").textContent = "k" + result.k + " · " + result.proofs + " full proofs verified";
        element("plot-time").textContent = seconds(elapsed);
        element("check-time").textContent = seconds(checked);
        element("file-size").textContent = result.bytes.toLocaleString() + " bytes · SHA-256";
        element("digest").textContent = result.digest;
        element("result").hidden = false;
    } catch {
        if (current === run) stop("The phone finished plotting but lost the check. Reconnect to the computer’s Wi-Fi and try again.", true);
    }
}

function start() {
    if (current || !jobs || document.hidden || element("start").disabled) return;
    const run = {k: size(), upload: new AbortController(), start: performance.now()};
    current = run;
    updateLending?.();
    element("sizes").disabled = true;
    element("start").hidden = true;
    element("stop").hidden = false;
    element("progress").hidden = false;
    element("result").hidden = true;
    element("stage").textContent = "Loading plotter";
    element("clock").textContent = "0 s";
    message(guidance(run.k));
    run.clock = setInterval(() => {
        if (current !== run) return;
        const elapsed = performance.now() - run.start;
        element("clock").textContent = Math.floor(elapsed / 1000) + " s";
        // Leave time for devices running WebAssembly in an interpreter. Once
        // the file is ready, allow time for both upload and proof verification.
        if (run.checking) return;
        const minutes = {18: 3, 20: 8, 22: 15}[run.k];
        if (elapsed >= minutes * 60000) {
            stop("Plotting reached the " + minutes + "-minute limit. Let the phone cool, then try k18.", true);
        }
    }, 500);
    function failed() {
        if (current === run) stop("The browser could not complete this plot. Close other tabs, reload and try k18 in an updated browser.", true);
    }
    try {
        run.worker = new Worker("worker.js");
        run.worker.onerror = run.worker.onmessageerror = failed;
        run.worker.onmessage = ({data}) => {
            if (current !== run) return;
            if (data.failed) failed();
            else if (data.stage) element("stage").textContent = data.stage;
            else verify(run, data);
        };
        run.worker.postMessage({k: run.k, group: jobs[run.k].group});
    } catch {
        failed();
    }
}

function pairing({android, apk, jobs}) {
    if ((!android.broker && !apk) || !/Android/i.test(navigator.userAgentData?.platform || navigator.userAgent)) return;
    element("pool").hidden = false;
    element("install").hidden = !apk;
    if (!android.broker) {
        element("pool-title").textContent = "Android test app";
        element("pairing").textContent = android.note;
        element("pair").hidden = true;
        return;
    }
    if (android.forwarding) {
        element("pool-title").textContent = "Local Android test only";
        if (!jobs[18]) {
            element("heading").textContent = "Connect with port forwarding.";
            element("intro").textContent = "Browser practice is unavailable. Check the computer's terminal for details.";
        }
    } else if (!android.managed) {
        // A link for a running pool should open on the pairing action.
        element("practice").before(element("pool"));
        element("heading").textContent = "Pair with your pool.";
        element("intro").textContent = "Check the pool address below. You choose when this phone starts lending.";
    }
    element("pairing").textContent = android.forwarding || (android.managed ?
        "In the Android app, tap Pair phone. Match the request on your computer before approving it." :
        "Tap Pair phone in the app and ask the pool owner to approve your request.");
    element("pair").href = "xchplot2://pair/" + android.broker +
        (android.identity ? "?pool=" + android.identity : "");
    element("broker").textContent = android.broker + (android.pool ? " · Pool " + android.pool : "");
}

element("sizes").onchange = choose;
element("start").onclick = start;
element("stop").onclick = () => stop("Stopped. Start again when ready.");
document.addEventListener("visibilitychange", () => {
    if (document.hidden && current) {
        stop(current.checking ? "Left this tab during the check. The computer may already have the result." :
            "Stopped when you left this tab. Start again and keep the screen on.");
    }
});

async function connect() {
    try {
        const response = await fetch("jobs");
        if (!response.ok) throw new Error();
        const setup = await response.json();
        pairing(setup);
        updateLending = enableLending(setup.android);
        const noWorker = element("pool").hidden && element("lending").hidden;
        element("practice").hidden = !setup.jobs[18];
        if (setup.android.broker && !setup.android.managed) {
            element("file-note").textContent = "The plotting computer saves the finished plots for testnet11. Practice files are discarded.";
            if (noWorker) {
                element("heading").textContent = "Browser lending is unavailable.";
                element("intro").textContent = setup.android.lending ?
                    "Open the link in an updated browser with WebAssembly enabled." :
                    "On Linux or Windows with browser lending, run xchplot2 phone --broker " + setup.android.broker + " and scan the new code.";
            }
        } else if (!setup.jobs[18] && noWorker) {
            element("heading").textContent = "Practice is unavailable.";
            element("intro").textContent = "The computer couldn’t prepare a test file. Check its terminal for the reason, restart the phone session and scan the new code.";
        }
        if (!setup.jobs[18]) return;
        if (!window.Worker || !window.WebAssembly) {
            message("Open this link in an updated browser with WebAssembly enabled.", true);
            return;
        }
        jobs = setup.jobs;
        checkTimeout = setup.check_timeout_ms;
        const inputs = document.querySelectorAll("#sizes input");
        for (const input of inputs) {
            input.disabled = !jobs[input.value];
            input.closest("label").hidden = input.disabled;
        }
        if (!jobs[size()]) inputs[0].checked = true;
        element("options").hidden = Object.keys(jobs).length < 2;
        element("start").disabled = false;
        element("sizes").disabled = false;
        choose();
    } catch {
        message("Open the current link from your computer. Use the same Wi-Fi and check that your VPN allows local connections.", true);
    }
}

connect();
