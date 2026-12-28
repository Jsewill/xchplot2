"use strict";
const el = id => document.getElementById(id);
let closed = false, busy = false, requests = "", last = "", offline = false, managed = false;
let session, poll, refresh;
function notice(message) {
    el("notice").textContent = message;
    el("notice").hidden = !message;
}
function finish(message) {
    closed = true;
    notice("");
    el("close").hidden = el("panels").hidden = el("footer").hidden = true;
    el("tab").hidden = el("checks").hidden = true;
    el("heading").textContent = "Session closed";
    el("intro").textContent = message;
}
async function action(path) {
    if (busy || closed || !session) return;
    busy = true;
    poll?.abort();
    notice("");
    if (path.startsWith("test/")) {
        last = "";
        el("phase").textContent = "Starting check";
        el("checks").dataset.state = "working";
        el("result").classList.remove("ok");
        el("result").textContent = "Requesting k" + path.slice(5) + " from the phone…";
        el("description").textContent = "Keep the phone plugged in and the screen on.";
        el("details").hidden = el("progress").hidden = true;
        el("quick").disabled = el("medium").disabled = el("full").disabled = true;
    }
    try {
        const response = await fetch("/" + path, {method:"POST", headers:{"X-Switchboard":session}});
        if (!response.ok) throw Error(await response.text());
        if (path === "stop") finish(managed ? "The test pool is closed. If you paired the Android app, forget this pool there." : "The phone link has expired.");
    } catch (error) { notice(error.message); }
    finally { busy = false; }
    if (!closed) update();
}
function browserActivity(worker) {
    el("tab").hidden = !worker?.active;
    if (!worker?.active) return;
    const t = worker.task;
    el("activity").textContent = t?.bytes ? "Receiving k" + t.k + " · " + Math.ceil(t.bytes / 1048576) + " MiB" :
        t ? "Plotting k" + t.k + " · strength " + t.strength :
        worker.sending ? "Sending to pool" :
        worker.request ? "Request " + worker.request + (worker.code ? " · Code " + worker.code : "") :
        !worker.connected ? "Connecting browser…" :
        worker.waiting ? "Browser waiting" : "Browser ready · " + worker.sent + " sent";
}
function render(d) {
    if (session && session !== d.url) {
        finish("A new session is running. Reload this page to open it and get the new phone link.");
        return;
    }
    session = d.url;
    managed = d.managed;
    el("close").disabled = false;
    el("browser").classList.toggle("ok", !!d.browser);
    if (d.browser_available === false) {
        el("instructions").textContent = d.lending ? "Open the link in your phone’s browser to lend its CPU." :
            d.forwarding ? "Open the link on the Android device with port forwarding." :
            "Open the link on your Android phone to pair with the pool.";
        el("browser").textContent = "Browser practice unavailable";
        el("practice").textContent = "Check the terminal and restart the phone session to try practice again.";
    } else if (d.browser) {
        const b = d.browser;
        el("browser").textContent = "k" + b.k + " · Every byte matches";
        el("practice").textContent = b.proofs + " full proofs verified. " +
            (b.ms == null ? "" : "Phone time " + (b.ms / 1000).toFixed(2) + " s. ") + "Test file discarded.";
    } else if (d.browser_checking) {
        el("browser").textContent = "Checking the k" + d.browser_checking + " practice plot…";
        el("practice").textContent = "Keep the phone tab visible until the check finishes.";
    } else if (d.browser_error) {
        el("browser").textContent = "Practice check stopped";
        el("practice").textContent = d.browser_error;
    }
    el("broker").textContent = d.broker;
    if (d.url.startsWith("http://127.")) {
        el("qr").hidden = true;
        el("installTitle").textContent = "Local test only";
        el("instructions").textContent = "This page runs on loopback. For a phone, restart with --address set to the computer’s private LAN or VPN address.";
    } else if (d.broker && !d.forwarding) {
        el("instructions").textContent = (d.shared ? "Open the link over your trusted private VPN." :
            "Open the link on your phone.") + " To install xchplot2 Worker on Android, choose Need the app?";
    }
    const pair = d.shared ? "In xchplot2 Worker, select Use private VPN and tap Pair phone." :
        "In xchplot2 Worker, tap Pair phone.";
    const tab = d.lender?.active ? d.lender : null;
    const pool = d.pool || tab?.pool;
    el("pool").textContent = pool ? "Pool " + pool : "";
    el("link").href = d.url;
    el("apk").hidden = !d.digest;
    el("digest").textContent = d.digest;
    browserActivity(tab);
    el("checks").hidden = !managed || (!d.accepting && !d.result.stage);
    const uploaded = d.lender?.uploaded_bytes ? " · " + (d.lender.uploaded_bytes / 1048576).toFixed(1) + " MiB from browser" : "";
    if (!managed) {
        el("connection").classList.toggle("ok", !!tab?.connected);
        el("connection").textContent = tab?.connected ? "Browser connected" :
            tab?.request ? "Match the request ID" : d.lending ? "Lend to your pool" :
            d.forwarding ? "Local Android test only" :
            d.broker ? "Pair with the existing pool" : "Browser only";
        el("steps").textContent = d.lender?.error || (tab?.code ?
            "Match both IDs with the phone. On the broker computer, approve the request with the code below." :
            tab?.request ?
            "Check the pool ID on the phone. Approve the matching request on the computer running the broker." :
            tab?.waiting && !tab.task && !tab.sending ? tab.waiting :
            tab ? "Keep the tab visible. Your plotting job decides when to use this worker." :
            d.broker && !d.forwarding ? pair + " After approval, choose Auto k28 and tap Start lending." +
                (d.lending ? " Browser workers need full-size plots enabled." : "") +
                " Approve matching requests on the pool owner’s computer. For Android app activity, check the phone or the Workers view in your fill." :
            d.lending ? "In the browser, allow full-size k28 plots and tap Start lending. Approve the request on the pool owner’s computer." :
            d.forwarding || d.note);
        el("requests").replaceChildren();
        el("total").textContent = d.lender?.sent || uploaded ? "Members sent · " + d.lender.sent + uploaded : "";
        return;
    }
    el("total").textContent = d.note ? "" : "Members accepted · " + d.delivered + uploaded;
    const {stage, k, seconds, members, proofs, size, error, active, elapsed, accepted} = d.result;
    const running = stage === "working" || stage === "checking";
    const pending = !d.note && d.pending.length && !d.count && !running;
    const title = d.note ? "Test pool unavailable" :
        d.count > 1 ? "More than one worker" : d.incompatible ? "Plotter versions don’t match" :
        d.count && running ? "Phone connected" : d.busy ? "Finishing the previous task" :
        d.accepting ? "Phone connected" :
        d.count ? "Waiting for resources" : running ? "Phone disconnected" :
        pending ? "Match the request ID" :
        d.approved && !tab ? "Start lending on the phone" : d.lending ? "Connect a worker" : "Pair the Android app";
    const hint = d.note || (d.count > 1 ? "Stop lending on the other phones for this comparison." :
        d.incompatible ? "Stop lending. Reload the phone page or install the matching Android app, then reconnect." :
        d.count && running ? "Keep the phone plugged in and the screen on until verification finishes." :
        d.busy ? "Leave the phone connected. You can start another check as soon as the phone finishes." :
        d.browser_worker && !d.accepting && tab?.waiting ? tab.waiting :
        d.large_note ? d.large_note :
        d.large ? "Ready for a full member. Try k28 sends over 1 GB from your phone." :
        d.accepting && d.checked ? (d.browser_worker ?
            "For k28, stop lending, allow full-size plots and reconnect. Check the new session with k18 first." :
            "For k28, stop lending on the phone, choose Auto k28 and start lending again.") :
        d.accepting ? "Choose Run k18 check. Keep the phone plugged in and the app or tab visible." :
        d.count ? "Check your phone for a power, network or memory message." :
        running ? "If the phone stopped lending, cancel this check. Check its power and connection before restarting." :
        pending ? "Approve only the request shown on your phone. Check that the pool ID matches too." :
        d.lender?.error || (d.approved && !tab ?
            "Plug in and tap Start lending. For the first check, leave 512 MiB selected in xchplot2 Worker." :
            pair + (d.lending ? " Or tap Start lending in your browser." : "") + " Match both IDs here before approving."));
    el("connection").classList.toggle("ok", !!d.accepting || (d.count === 1 && !d.incompatible && running));
    el("connection").textContent = title;
    el("steps").textContent = hint;
    const ids = pending ? d.pending.join() : "";
    if (requests !== ids) {
        requests = ids;
        el("requests").replaceChildren();
        if (pending) for (const id of d.pending) {
            const item = document.createElement("div");
            item.className = "inline";
            const code = document.createElement("code");
            code.textContent = id;
            item.append(code);
            for (const label of ["Approve", "Deny"]) {
                const button = document.createElement("button");
                button.className = label === "Approve" ? "primary" : "";
                button.textContent = label;
                button.onclick = () => action(label.toLowerCase() + "/" + id);
                item.append(button);
            }
            el("requests").append(item);
        }
    }
    el("quick").disabled = el("medium").disabled = el("full").disabled = !d.accepting || running;
    el("full").hidden = !(d.large || d.large_note) || running;
    el("full").disabled ||= !d.large;
    el("cancel").hidden = !running;
    const changed = JSON.stringify([d.result, d.note, d.count, !!tab?.task?.bytes, !!tab?.sending]);
    if (last === changed) return;
    last = changed;
    const done = stage === "verified";
    const received = accepted === members && members > 0;
    const sending = tab?.task?.bytes || tab?.sending;
    el("checks").dataset.state = stage || "ready";
    el("phase").textContent = done ? "Last worker check" : running ? "Worker check in progress" : "Test pool";
    el("result").classList.toggle("ok", done);
    const resultTitle = done ? "k" + k + " plot verified" :
        stage === "failed" ? "Check stopped" : stage === "checking" ? "Verifying the k" + k + " plot…" :
        d.note && running ? "Waiting for a check update…" :
        running && received ? "Finishing the k" + k + " file…" :
        running && !d.count ? "Waiting for the phone to reconnect…" :
        running && sending ? "Receiving k" + k + " from the browser…" :
        active ? "Plotting k" + k + " on the phone…" :
        running ? "Requesting k" + k + " from the phone…" : "Phone ready";
    if (el("result").textContent !== resultTitle) el("result").textContent = resultTitle;
    el("description").textContent = done ? "Byte-for-byte match with the CPU reference. The test file has been removed." :
        error || (stage === "working" && d.note ? "You can still cancel the check while waiting for the broker." :
            stage === "working" && !d.count && !received ? "Check the connection, or cancel to restart the check." :
            stage === "working" && received ? "All members arrived. This computer is completing the file." :
            stage === "working" ? "Keep the phone plugged in and the screen on. The count updates when each delivery arrives." :
            stage === "checking" ? "Comparing the file with the CPU reference and checking full proofs." :
            "Check three small k18 members first. Keep the phone plugged in and the screen on.");
    el("progress").hidden = !running || elapsed == null;
    if (!el("progress").hidden) {
        el("progress").textContent = (accepted == null ? "" :
            accepted + " of " + members + (members === 1 ? " member" : " members") + " received · ") +
            (elapsed >= 60 ? Math.floor(elapsed / 60) + "m " : "") + (elapsed % 60) + "s elapsed";
    }
    const details = el("details");
    details.hidden = !done;
    details.replaceChildren();
    if (done) for (const [label, value] of [[members === 1 ? "Member" : "Members",members],["Received",(size/1048576).toFixed(1)+" MiB"],
                                           ["Plot and write",seconds+" s"],["Full proofs",proofs]]) {
        const metric = document.createElement("div"), number = document.createElement("strong");
        number.textContent = value;
        const caption = document.createElement("small");
        caption.textContent = label;
        metric.append(number, caption);
        details.append(metric);
    }
}
async function update() {
    clearTimeout(refresh);
    if (closed || busy) return;
    const run = poll = new AbortController();
    let delay = 1800;
    try {
        const response = await fetch("/state", {signal:run.signal});
        if (!response.ok) throw Error();
        const state = await response.json();
        if (run.signal.aborted) return;
        if (offline) notice("");
        offline = false;
        render(state);
        // Small checks can finish in a second. Slow back down for long
        // transfers, idle sessions and background tabs.
        if (!document.hidden && state.managed) {
            const result = state.result;
            if (result.stage === "working" || result.stage === "checking")
                delay = result.elapsed < 5 ? 350 : 1000;
            else if (state.accepting) delay = 850;
        }
    } catch {
        if (run.signal.aborted) return;
        offline = true;
        last = "";
        notice("Can't reach the lab. Check the local process or restart the test.");
        el("tab").hidden = true;
        if (!el("checks").hidden && el("checks").dataset.state !== "verified") {
            el("checks").dataset.state = "offline";
            el("phase").textContent = "Status unavailable";
            el("result").textContent = "Waiting for the computer…";
            el("description").textContent = "This page will try to reconnect.";
            el("progress").hidden = true;
        }
        el("connection").classList.remove("ok");
        el("connection").textContent = "Lab unavailable";
        el("steps").textContent = "Waiting for the computer to reconnect.";
        el("close").disabled = true;
        requests = "";
        el("requests").replaceChildren();
        el("quick").disabled = el("medium").disabled = el("full").disabled = true;
    } finally {
        if (!closed && !run.signal.aborted) refresh = setTimeout(update, delay);
    }
}
el("quick").onclick = () => action("test/18");
el("medium").onclick = () => action("test/22");
el("cancel").onclick = () => action("cancel");
el("disconnect").onclick = () => action("disconnect");
el("full").onclick = () => {
    if (confirm("Run one k28 member? Allow over 1 GB of data. Use unmetered Wi-Fi. A browser can take tens of minutes. Keep the phone cool.")) action("test/28");
};
el("close").onclick = () => {
    if (confirm(managed ? "Remove this test pool? Android workers will need to pair again next time." :
        el("broker").textContent ? "Close this phone link? Your existing pool will keep running." :
        "Close this phone link?")) action("stop");
};
update();
