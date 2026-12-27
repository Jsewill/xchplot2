// Use the same synthetic k18 input as the desktop CPU qualification check.
(() => {
  const byId = (id) => document.getElementById("try-" + id);
  const dialog = document.getElementById("try");
  if (!dialog.showModal) return;

  const run = byId("run");
  const steps = [...byId("steps").children];
  const reference = "5451f4350f9020b2e09dc4120c2b612e042162c94a50a216038c1817a89c3caa";
  let worker, timeout, download;

  function clear() {
    clearTimeout(timeout);
    worker?.terminate();
    worker = null;
    if (download) URL.revokeObjectURL(download);
    download = null;
    byId("save").removeAttribute("href");
    byId("result").hidden = byId("next").hidden = true;
  }

  function progress(step, title, info) {
    byId("title").textContent = title;
    byId("info").textContent = info;
    steps.forEach((el, i) => {
      el.classList.toggle("done", i < step);
      if (i === step) el.setAttribute("aria-current", "step");
      else el.removeAttribute("aria-current");
    });
  }

  function reset(title, info) {
    clear();
    progress(-1, title, info);
    run.textContent = "Try again";
  }

  function stop() {
    reset("Practice stopped.", "The temporary plot has been discarded. Return here to try again.");
  }

  function failed() {
    reset(
      "Couldn’t finish the plot.",
      "Check your connection, close other tabs to free memory and try again.",
    );
  }

  function start() {
    clear();
    if (!window.Worker || !window.WebAssembly || !window.crypto?.subtle) {
      reset(
        "A browser update may help.",
        "Open this site over HTTPS in a recent browser with WebAssembly enabled.",
      );
      return;
    }
    run.textContent = "Stop";
    progress(
      0,
      "Making your plot…",
      "Keep this tab visible. One CPU thread is working in memory on this device.",
    );
    try {
      const task = new Worker("plotter/worker.js");
      worker = task;
      function failTask() {
        if (worker === task) failed();
      }
      timeout = setTimeout(failTask, 120000);
      task.onerror = task.onmessageerror = failTask;
      task.onmessage = async ({ data }) => {
        if (worker !== task) return;
        if (data.failed) return failed();
        if (data.stage) {
          if (data.stage === "Encoding file")
            progress(
              1,
              "Writing the file…",
              "The plotter is packing the results into a .gplot file in memory.",
            );
          return;
        }
        try {
          progress(2, "Checking the file…", "Comparing your file with the desktop sample on this device.");
          const hash = await crypto.subtle.digest("SHA-256", data.file);
          if (worker !== task) return;
          const digest = Array.from(new Uint8Array(hash), (n) => n.toString(16).padStart(2, "0")).join("");
          if (digest !== reference) {
            reset(
              "The files differ.",
              "Reload this page and try again. If the mismatch persists, please report your browser and device.",
            );
            return;
          }
          const url = URL.createObjectURL(new Blob([data.file], { type: "application/octet-stream" }));
          clear();
          download = url;
          byId("save").href = download;
          byId("size").textContent = data.file.byteLength.toLocaleString() + " bytes";
          byId("digest").textContent = digest;
          byId("result").hidden = byId("next").hidden = false;
          progress(
            3,
            "Your plot matches.",
            "Your browser made this file in " +
              (data.elapsed / 1000).toFixed(2) +
              " seconds. It matches the desktop sample. Save it here or close to discard it.",
          );
          run.textContent = "Run again";
        } catch {
          failTask();
        }
      };
      task.postMessage({ k: 18, group: "ab".repeat(32) });
    } catch {
      failed();
    }
  }

  for (const link of document.querySelectorAll("[data-try]")) {
    link.addEventListener("click", (event) => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      dialog.showModal();
      start();
    });
  }
  run.addEventListener("click", () => (worker ? stop() : start()));
  byId("close").addEventListener("click", () => dialog.close());
  dialog.addEventListener("close", () => {
    // A queued close event can arrive after the dialog has reopened.
    if (!dialog.open) clear();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && worker) stop();
  });
  // A shared link can open the panel. Only a deliberate click may run the CPU.
  if (location.hash === "#try") dialog.showModal();
})();
