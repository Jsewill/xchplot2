const byId = (name) => document.getElementById(name);

const picker = document.querySelector(".screen-picker");
for (const button of picker.children) {
  button.addEventListener("click", () => {
    for (const choice of picker.children) {
      choice.setAttribute("aria-pressed", String(choice === button));
      byId(choice.getAttribute("aria-controls")).hidden = choice !== button;
    }
  });
}
picker.hidden = false;

// A deliberately small, illustrative example for one unassigned member.
const slow = byId("slow"),
  busy = byId("busy"),
  queue = byId("queue");
function compare() {
  const candidates = [
    ["Desktop", 8, 1, !busy.checked],
    ["Laptop", 14, 1, true],
    ["Remote", 3, slow.checked ? 16 : 2, true],
  ];
  const slot = queue.checked ? 20 : 0;
  const cases = candidates.map(([name, compute, transfer, available]) => {
    const waits = Math.max(0, slot - (compute + transfer));
    return {
      name,
      available,
      parts: [compute, transfer, waits, 2],
      total: available ? compute + transfer + waits + 2 : Infinity,
    };
  });
  const first = Math.min(...cases.map((row) => row.total));
  const arrivals = cases.filter((row) => row.total === first);
  const names = ["compute", "transfer", "wait", "write"];
  const fragment = document.createDocumentFragment();
  for (const row of cases) {
    const element = document.createElement("div");
    element.className = "timeline" + (row.total === first ? " best" : "");
    const full = row.parts.map((n, i) => names[i] + " " + n + " s").join(", ");
    const chart = row.parts
      .map((n, i) =>
        n > 0
          ? '<span class="part ' +
            names[i] +
            '" style="width:' +
            (n * 100) / 22 +
            '%" aria-hidden="true">' +
            n +
            "</span>"
          : "",
      )
      .join("");
    element.innerHTML =
      '<span class="worker">' +
      row.name +
      "</span>" +
      (row.available
        ? '<div class="segments" role="img" aria-label="' +
          full +
          '">' +
          chart +
          "</div><strong>" +
          row.total +
          " s</strong>"
        : '<span class="unavailable">Busy · no new work</span>');
    fragment.appendChild(element);
  }
  byId("paths").replaceChildren(fragment);
  let decision, reason;
  if (arrivals.length > 1) {
    decision = "The drive sets the pace";
    reason =
      "Every available worker can deliver before the drive is free. The file finishes in 22 seconds regardless of who takes the job. Another GPU would save no time here.";
  } else if (arrivals[0].name === "Desktop") {
    decision = "The desktop finishes first";
    reason =
      "The server computes five seconds faster, but the transfer costs fifteen extra seconds. The nearby desktop saves ten seconds on this file.";
  } else if (arrivals[0].name === "Laptop") {
    decision = "The laptop finishes first";
    reason =
      "The desktop is busy. With a one-second transfer, the laptop beats the remote GPU to disk by four seconds.";
  } else {
    decision = "The remote server finishes first";
    reason =
      "Three seconds to compute and two to send leave the result ready to write after five seconds. The plotter finishes the file two seconds later.";
  }
  byId("decision").textContent = decision;
  byId("because").textContent = reason;
  byId("restore").disabled = !slow.checked && !queue.checked && !busy.checked;
}
for (const choice of [slow, busy, queue]) choice.addEventListener("change", compare);
byId("restore").addEventListener("click", () => {
  slow.checked = busy.checked = queue.checked = false;
  compare();
  slow.focus();
});
compare();
document.querySelector(".conditions").hidden = false;
byId("restore").hidden = false;

// Only read the project's own static directory. Browsing the guide must
// never contact community hosts or imply that an entry is currently live.
const pools = byId("community-pools");
pools.addEventListener("toggle", async () => {
  if (!pools.open || pools.dataset.loaded) return;
  pools.dataset.loaded = "true";
  const status = byId("pool-status");
  status.textContent = "Reading the project list…";
  try {
    const response = await fetch("market.json", { credentials: "omit", redirect: "error" });
    if (!response.ok) throw new Error();
    const directory = await response.json();
    if (directory.network !== "testnet11" || !Array.isArray(directory.pools) || directory.pools.length > 64)
      throw new Error();
    const list = byId("pool-list");
    const rows = directory.pools.map(({ name, link }) => {
      const entry = /^xchplot2:\/\/pool\/([0-9a-f.:\[\]]+:\d+)\/(?:0x)?([0-9a-f]{64})$/i.exec(link);
      if (!entry || typeof name !== "string" || !name.trim()) throw new Error();
      const row = document.createElement("li");
      const pin = document.createElement("span");
      pin.textContent = `ID ${entry[2].slice(0, 12)}`;
      row.append(`${name} · ${entry[1]} `, pin);
      return row;
    });
    list.replaceChildren(...rows);
    list.hidden = rows.length === 0;
    status.textContent = rows.length
      ? "Listed pools"
      : "No pools are listed yet. You can still use a private invitation or a community directory.";
  } catch {
    delete pools.dataset.loaded;
    status.textContent = "The list is unavailable. Reopen this section to retry or use a saved pool.";
  }
});
function showLinkedPoolList() {
  if (location.hash === "#community-pools") pools.open = true;
}
window.addEventListener("hashchange", showLinkedPoolList);
showLinkedPoolList();
