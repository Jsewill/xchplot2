"use strict";
const el = id => document.getElementById(id);
let closed = false, busy = false, requests = "", last = "", offline = false, managed = false;
function notice(message) {
    el("notice").textContent = message;
    el("notice").hidden = !message;
}
async function action(path) {
    if (busy || closed) return;
    busy = true;
    notice("");
    try {
        const response = await fetch("/" + path, {method:"POST", headers:{"X-Switchboard":"local"}});
        if (!response.ok) throw Error(await response.text());
        if (path === "stop") {
            closed = true;
            el("close").hidden = el("tests").hidden = el("requests").hidden = el("install").hidden = true;
            el("connection").textContent = "Session closed";
            el("steps").textContent = managed ? "Stop lending and forget this temporary pool on the phone." : "The phone link has expired.";
            el("android").hidden = true;
        }
    } catch (error) { notice(error.message); }
    finally { busy = false; }
    if (!closed) update();
}
function render(d) {
    managed = d.managed;
    if (d.browser) {
        const b = d.browser;
        el("browser").textContent = "k" + b.k + " · Every byte matches";
        el("browser").classList.add("ok");
        el("practice").textContent = b.proofs + " full proofs verified. " +
            (b.ms == null ? "" : "Phone time " + (b.ms / 1000).toFixed(2) + " s. ") + "Test file discarded.";
    }
    el("broker").textContent = d.broker;
    if (d.broker.startsWith("127.")) {
        el("qr").hidden = true;
        el("installTitle").textContent = "Emulator session";
        el("instructions").textContent = "This lab runs on loopback. For a real phone, start it with the computer’s LAN address and scan the QR code shown here.";
    }
    el("pool").textContent = d.pool ? "Pool " + d.pool : "";
    el("link").href = d.url;
    el("apk").hidden = !d.digest;
    el("digest").textContent = d.digest;
    el("android").hidden = !managed || (!d.count && !d.result.stage);
    if (!managed) {
        el("connection").textContent = d.broker ? "Pair with the existing pool" : "Browser only";
        el("steps").textContent = d.note;
        el("requests").replaceChildren();
        el("total").textContent = "";
        return;
    }
    el("total").textContent = "Members accepted · " + d.delivered;
    const {stage, k, seconds, members, proofs, size, error, active, elapsed} = d.result;
    const running = stage === "working" || stage === "checking";
    const pending = d.pending.length && !d.count && !running;
    const title = d.count > 1 ? "More than one worker" : d.accepting ? "Phone connected" :
        d.count ? "Waiting for resources" : running ? "Phone disconnected" :
        pending ? "Match the request ID" :
        d.approved ? "Start lending on the phone" : "Pair the Android app";
    const hint = d.count > 1 ? "Stop lending on the other phones for this comparison." :
        d.count && running ? "Keep the phone plugged in and the app open until verification finishes." :
        d.large ? "Ready for a full member. Try k28 sends over 1 GB from your phone." :
        d.accepting && d.checked ? "For k28, stop lending on the phone, choose Auto k28 and start lending again." :
        d.accepting ? "Ready to receive work. Keep the app in the foreground." :
        d.count ? "Check your phone for a power, network or memory message." :
        running ? "If the phone stopped lending, cancel this check. Check its power and Wi-Fi before restarting." :
        pending ? "Approve only the request shown on your phone. Check that the pool ID matches too." :
        d.approved ? "Plug in and tap Start lending. If you forgot this pool, pair again and repeat the small check." :
        "Open the app from the phone page and tap Pair phone. Match the request here before approving.";
    el("connection").classList.toggle("ok", d.accepting);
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
        active ? "Phone working on k" + k :
        stage === "working" ? "Requesting k" + k + " work…" : "Check the worker";
    el("description").textContent = done ? "Byte-for-byte match with the CPU reference. The test file has been removed." :
        error || (stage === "working" ? Math.floor(elapsed / 60) + "m " + (elapsed % 60) + "s elapsed. " +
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
let refresh;
async function update() {
    clearTimeout(refresh);
    if (closed) return;
    try {
        const response = await fetch("/state");
        if (!response.ok) throw Error();
        const state = await response.json();
        if (!closed && !busy) {
            if (offline) notice("");
            offline = false;
            render(state);
        }
    } catch {
        offline = true;
        if (!closed) notice("Can't reach the lab. Check the local process or restart the test.");
        el("quick").disabled = el("medium").disabled = el("full").disabled = true;
    } finally {
        clearTimeout(refresh);
        if (!closed) refresh = setTimeout(update, 1800);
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
                          "Close this phone link? Your existing pool will keep running.")) action("stop");
};
update();
