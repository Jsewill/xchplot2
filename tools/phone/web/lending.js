"use strict";

// The tab owns the heartbeat. A blocked plot worker can always be stopped
// here. Closing the tab also releases the lease on the desktop after 30 s.
function enableLending(pool) {
    if (!pool.lending || !window.Worker || !window.WebAssembly) return;
    const el = id => document.getElementById(id);
    const panel = el("lending");
    const full = el("allow-full");
    const start = el("lend");
    const stop = el("leave");
    const status = el("lend-status");
    const live = el("live");
    const delivery = el("delivery");
    const appAvailable = !el("pool").hidden;
    let run;
    panel.hidden = false;
    el("lend-address").textContent = pool.broker;
    if (!pool.managed) {
        el("practice").before(panel);
        el("heading").textContent = "Help your farm.";
        el("intro").textContent = "This tab can generate plot members. Your computer keeps the keys and writes the plots.";
        el("lend-title").textContent = "Lend one CPU thread";
        el("offer-note").textContent = "Allow full-size work to join this pool. Check its address before starting.";
    }
    function controls() {
        start.disabled = !!current || (!pool.managed && !full.checked);
        start.hidden = !!run;
        stop.hidden = !run;
        full.disabled = !!run;
        el("start").disabled = !!run || !jobs;
        if (jobs) el("practice").hidden = !!run;
        if (appAvailable) el("pool").hidden = !!run;
        el("intro").hidden = !!run;
        el("offer").hidden = !!run;
        live.hidden = !run;
    }
    function tell(text, error = false) {
        if (status.textContent === text && status.classList.contains("error") === error) return;
        status.textContent = text;
        status.classList.toggle("error", error);
    }
    async function post(action, token) {
        const headers = {"Content-Type":"application/octet-stream"};
        if (token) headers["X-Lending"] = token;
        const abort = new AbortController();
        const timer = setTimeout(() => abort.abort(), 7000);
        try {
            const response = await fetch("lend/" + action, {
                method:"POST", body:new Uint8Array(), headers, signal:abort.signal,
                keepalive:action === "stop"
            });
            if (!response.ok) throw Error(await response.text() || "Check the computer's phone session.");
            if (action !== "stop") return await response.json();
        } finally { clearTimeout(timer); }
    }
    function end(message, error) {
        const previous = run;
        if (!previous) return;
        run = null;
        clearTimeout(previous.timer);
        clearInterval(previous.clock);
        previous.worker?.terminate();
        if (previous.token) post("stop", previous.token).catch(() => {});
        controls();
        tell(message, error);
    }
    function renderTime() {
        const elapsed = Math.floor((performance.now() - run.since) / 1000);
        el("lend-time").textContent = Math.floor(elapsed / 60) + "m " + (elapsed % 60) + "s";
    }
    function produce(task) {
        if ((!full.checked && task.k > 22) || !/^[0-9a-f]{64}$/.test(task.plot)) {
            end("The assignment is outside your offer. Check the pool before reconnecting.", true);
            return;
        }
        run.id = task.id;
        let worker = null;
        const failed = () => {
            if (run?.worker === worker) end("The browser couldn’t finish this member. Free memory or use the desktop plotter. The pool can reassign it.", true);
        };
        try {
            worker = run.worker = new Worker("producer.js");
            worker.onerror = worker.onmessageerror = failed;
            worker.onmessage = ({data}) => {
                if (run?.worker !== worker) return;
                if (data.failed === "load") {
                    end("The plotter couldn’t load. Check your connection, then reopen the computer’s link in an updated browser.", true);
                } else if (data.failed === "network") {
                    end("The transfer stopped. Check your connection and reconnect to the pool.", true);
                } else if (data.failed === "withdrawn" || data.done) {
                    run.withdrawn = data.failed === "withdrawn";
                    worker.terminate();
                    run.worker = null;
                    delivery.hidden = true;
                    el("lend-state").textContent = data.done ? "Finishing delivery" : "Assignment ended";
                } else if (data.failed) failed();
                else {
                    delivery.max = data.total;
                    delivery.value = data.rows;
                    delivery.hidden = false;
                    el("lend-state").textContent = "Sending · " + Math.floor(data.rows * 100 / data.total) + "% · " +
                        Math.ceil(data.bytes / 1048576) + " MiB";
                }
            };
            worker.postMessage({task, token:run.token});
            el("lend-state").textContent = "Plotting k" + task.k + " · strength " + task.strength;
        } catch { failed(); }
    }
    function render(state) {
        if (!state.active) return end(state.error || "This session ended. Start lending again when you’re ready.", !!state.error);
        if (state.failed !== run.failed || state.sent !== run.sent) {
            run.lastFailed = state.failed > run.failed;
            run.failed = state.failed;
            run.sent = state.sent;
        }
        el("lend-count").textContent = String(state.sent);
        el("lend-bytes").textContent = (state.uploaded_bytes / 1048576).toFixed(1) + " MiB";
        el("request").hidden = !state.request;
        if (state.request) {
            el("request-id").textContent = state.request;
            el("pool-id").textContent = state.pool;
        }
        if (state.task?.id !== run.id) {
            run.worker?.terminate();
            run.worker = null;
            delivery.hidden = true;
            run.id = undefined;
            run.withdrawn = false;
            if (state.task) produce(state.task);
        } else if (state.task && run.withdrawn) {
            return end("The computer couldn’t accept this member. Check the pool and restart lending.", true);
        }
        if (!run) return;
        if (state.task) {
            tell((state.task.k === 28 ? "A full member can take tens of minutes. " : "") +
                "Keep this tab visible and the screen on. Stop if the device gets hot.");
        } else if (state.request) {
            el("lend-state").textContent = "Awaiting approval";
            tell(state.needs_code ? "Check both IDs. The code to approve this request is on the computer’s phone page." :
                "Check the pool and request IDs, then approve on " + (pool.managed ? "the computer’s page." : "the pool owner’s computer."));
        } else if (!state.connected) {
            el("lend-state").textContent = "Connecting";
            tell("Keep this tab open while the computer contacts the broker.");
        } else if (state.waiting && !state.sending) {
            el("lend-state").textContent = "Waiting for the computer";
            tell(state.waiting);
        } else {
            el("lend-state").textContent = state.sending ? "Finishing delivery" : "Ready for work";
            tell(run.lastFailed ? "A task stopped. Check the computer for details." : pool.managed ?
                "Choose a check on the computer. Leave this tab open." :
                "The pool assigns work when this device can help. Keep this tab open.");
        }
    }
    async function poll(session) {
        try {
            const state = await post("status", session.token);
            if (session !== run) return;
            session.misses = 0;
            render(state);
        } catch {
            if (session !== run) return;
            if (++session.misses >= 3) return end("Lost the computer. Check your connection, then reconnect.", true);
            tell("Waiting for the computer to reconnect…");
        }
        if (session === run) session.timer = setTimeout(() => poll(session), 1300);
    }
    start.onclick = async () => {
        if (run || start.disabled || document.hidden) return;
        const session = run = {since:performance.now(), misses:0, sent:0, failed:0};
        controls();
        el("lend-state").textContent = "Connecting";
        el("request").hidden = true;
        delivery.hidden = true;
        el("lend-count").textContent = "0";
        el("lend-bytes").textContent = "0 MiB";
        tell("Asking the computer to connect…");
        renderTime();
        session.clock = setInterval(renderTime, 1000);
        try {
            const {token} = await post(full.checked ? "full" : "small");
            if (session !== run) return post("stop", token).catch(() => {});
            session.token = token;
            poll(session);
        } catch (err) {
            if (session === run) end(err.name === "TypeError" || err.name === "AbortError" ?
                "Check your connection and open the current link from the computer." : err.message, true);
        }
    };
    full.onchange = controls;
    stop.onclick = () => end("Stopped lending. The pool can reassign unfinished work.");
    function leave() { end("Lending stopped when you left the tab. Tap Start lending to reconnect."); }
    document.addEventListener("visibilitychange", () => { if (document.hidden) leave(); });
    window.addEventListener("pagehide", leave);
    controls();
    return controls;
}
