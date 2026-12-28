// One wasm instance per assigned member. A synchronous request in this
// dedicated worker provides backpressure without blocking the phone UI.
"use strict";
self.onmessage = async ({data: {token, task}}) => {
    let seq = 0, bytes = 0, rows = 0, last = 0;
    let problem = "load";
    function sendFrame(frame) {
        problem = "network";
        const path = "lend/" + task.id + "/" + seq;
        for (let attempt = 0; ; attempt++) {
            const xhr = new XMLHttpRequest();
            xhr.open("POST", path, false);
            xhr.setRequestHeader("Content-Type", "application/octet-stream");
            xhr.setRequestHeader("X-Lending", token);
            try {
                xhr.send(frame);
            } catch (err) {
                // A lost acknowledgement can be retried with the identical
                // sequence number. The computer accepts it only once.
                if (!attempt) continue;
                throw err;
            }
            if (!xhr.status && !attempt) continue;
            if (xhr.status === 409) problem = "withdrawn";
            if (xhr.status !== 200) throw Error("Delivery stopped");
            break;
        }
        seq++;
        bytes += frame.byteLength;
        // Measure only acknowledged rows. Variable-length frames make a
        // byte estimate inaccurate, especially for the final frame.
        const header = new DataView(frame.buffer, frame.byteOffset, 8);
        rows += header.getUint32(4, true);
        if (performance.now() - last > 300 || seq === 1) {
            last = performance.now();
            self.postMessage({bytes, rows, total:header.getUint32(0, true)});
        }
        problem = "memory";
    }
    try {
        importScripts("plotter.js");
        const module = await BrowserPlotter({sendFrame});
        problem = "memory";
        const result = module.callMain(["lend", String(task.k), String(task.strength), task.plot]);
        if (result || !seq) throw Error("Generation failed");
        self.postMessage({done:true, bytes});
    } catch {
        self.postMessage({failed:problem});
    }
};
