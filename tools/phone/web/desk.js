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
    el("heading").textContent = "Session closed";
    el("intro").textContent = message;
}
async function action(path) {
    if (busy || closed || !session) return;
    busy = true;
    poll?.abort();
    notice("");
    try {
        const response = await fetch("/" + path, {method:"POST", headers:{"X-Switchboard":session}});
        if (!response.ok) throw Error(await response.text());
        if (path === "stop") finish(managed ? "Stop lending and forget this temporary pool on the phone." : "The phone link has expired.");
    } catch (error) { notice(error.message); }
    finally { busy = false; }
    if (!closed) update();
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
        el("instructions").textContent = d.forwarding ? "Open the link on the Android device with port forwarding." :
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
        el("instructions").textContent = "This page runs on loopback. For Wi-Fi, restart the session with --address set to the computer’s LAN address.";
    }
    el("pool").textContent = d.pool ? "Pool " + d.pool : "";
    el("link").href = d.url;
    el("apk").hidden = !d.digest;
    el("digest").textContent = d.digest;
    el("android").hidden = !managed || (!d.accepting && !d.result.stage);
    if (!managed) {
        el("connection").textContent = d.forwarding ? "Local Android test only" :
            d.broker ? "Pair with the existing pool" : "Browser only";
        el("steps").textContent = d.forwarding || d.note;
        el("requests").replaceChildren();
        el("total").textContent = "";
        return;
    }
    el("total").textContent = d.note ? "" : "Members accepted · " + d.delivered;
    const {stage, k, seconds, members, proofs, size, error, active, elapsed} = d.result;
    const running = stage === "working" || stage === "checking";
    const pending = !d.note && d.pending.length && !d.count && !running;
    const title = d.note ? "Test pool unavailable" :
        d.count > 1 ? "More than one worker" : d.incompatible ? "Plotter versions don’t match" :
        d.count && running ? "Phone connected" : d.busy ? "Finishing the previous task" :
        d.accepting ? "Phone connected" :
        d.count ? "Waiting for resources" : running ? "Phone disconnected" :
        pending ? "Match the request ID" :
        d.approved ? "Start lending on the phone" : "Pair the Android app";
    const hint = d.note || (d.count > 1 ? "Stop lending on the other phones for this comparison." :
        d.incompatible ? "Stop lending. Install the Android app that matches this computer’s xchplot2 build, then start lending again." :
        d.count && running ? "Keep the phone plugged in and the app open until verification finishes." :
        d.busy ? "Leave the app open. You can start another check as soon as the phone finishes." :
        d.large ? "Ready for a full member. Try k28 sends over 1 GB from your phone." :
        d.accepting && d.checked ? "For k28, stop lending on the phone, choose Auto k28 and start lending again." :
        d.accepting ? "Ready to receive work. Keep the app in the foreground." :
        d.count ? "Check your phone for a power, network or memory message." :
        running ? "If the phone stopped lending, cancel this check. Check its power and Wi-Fi before restarting." :
        pending ? "Approve only the request shown on your phone. Check that the pool ID matches too." :
        d.approved ? "Plug in and tap Start lending. If you forgot this pool, pair again and repeat the small check." :
        "Open the app from the phone page and tap Pair phone. Match the request here before approving.");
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
    el("full").hidden = !d.large || running;
    el("cancel").hidden = !running;
    if (last === JSON.stringify(d.result)) return;
    last = JSON.stringify(d.result);
    const done = stage === "verified";
    el("result").classList.toggle("ok", done);
    el("result").textContent = done ? "k" + k + " plot verified" :
        stage === "failed" ? "Check stopped" : stage === "checking" ? "Verifying the file…" :
        d.note && running ? "Waiting for a check update…" : active ? "Phone working on k" + k :
        stage === "working" ? "Requesting k" + k + " work…" : "Check the worker";
    el("description").textContent = done ? "Byte-for-byte match with the CPU reference. The test file has been removed." :
        error || (stage === "working" && d.note ? "You can still cancel the check while waiting for the broker." :
            stage === "working" ? Math.floor(elapsed / 60) + "m " + (elapsed % 60) + "s elapsed. " +
            (k === 28 ? "One member can take several minutes. Delivered totals update after the transfer." :
            "The computer waits for three members before checking the file.") :
            stage === "checking" ? "Comparing the file with the CPU reference and checking full proofs." :
            "Start with three small k18 members. Keep the phone plugged in and the app open until verification finishes.");
    const details = el("details");
    details.hidden = !done;
    details.replaceChildren();
    if (done) for (const [label, value] of [[members === 1 ? "Member" : "Members",members],["Received",(size/1048576).toFixed(1)+" MiB"],
                                           ["To file",seconds+" s"],["Full proofs",proofs]]) {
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
    try {
        const response = await fetch("/state", {signal:run.signal});
        if (!response.ok) throw Error();
        const state = await response.json();
        if (run.signal.aborted) return;
        if (offline) notice("");
        offline = false;
        render(state);
    } catch {
        if (run.signal.aborted) return;
        offline = true;
        notice("Can't reach the lab. Check the local process or restart the test.");
        el("connection").classList.remove("ok");
        el("connection").textContent = "Lab unavailable";
        el("steps").textContent = "Waiting for the computer to reconnect.";
        el("close").disabled = true;
        requests = "";
        el("requests").replaceChildren();
        el("quick").disabled = el("medium").disabled = el("full").disabled = true;
    } finally {
        if (!closed && !run.signal.aborted) refresh = setTimeout(update, 1800);
    }
}
el("quick").onclick = () => action("test/18");
el("medium").onclick = () => action("test/22");
el("cancel").onclick = () => action("cancel");
el("full").onclick = () => {
    if (confirm("Run one k28 member? Allow over 1 GB of Wi-Fi traffic and several minutes of CPU work. Keep the phone cool.")) action("test/28");
};
el("close").onclick = () => {
    if (confirm(managed ? "Remove this test pool? Android workers will need to pair again next time." :
        el("broker").textContent ? "Close this phone link? Your existing pool will keep running." :
        "Close this phone link?")) action("stop");
};
update();
