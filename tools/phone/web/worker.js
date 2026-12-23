// Dedicated, single-use worker. Termination releases the wasm heap and MEMFS.
self.onmessage = async ({data: {k, group}}) => {
    try {
        importScripts("plotter.js");
        const module = await BrowserPlotter({
            print(line) {
                if (line === "encoding") self.postMessage({stage: "Encoding file"});
            }
        });
        self.postMessage({stage: "Generating tables"});
        const start = performance.now();
        if (module.callMain([String(k), group]) !== 0) throw new Error("Plotting failed");
        const elapsed = performance.now() - start;
        const file = module.FS.readFile("member.gplot");
        self.postMessage({file, elapsed}, [file.buffer]);
    } catch (error) {
        console.error(error);
        self.postMessage({failed: true});
    }
};
