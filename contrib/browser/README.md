# Browser CPU plotter

[Try it in the browser](https://jsewill.github.io/xchplot2/#try) or
[connect a phone](../../guides/phone.md). Both run the same WebAssembly
worker. The public demo checks the fixed k18 sample locally.
`xchplot2 phone` uses new inputs and checks the file and proofs on the
computer. It also offers k20 and k22 when memory allows.

## Update the embedded plotter

The desktop build embeds the files under `tools/phone/web`. Pages serves
only the worker, generated loader, WebAssembly module and license notices
from that directory. Users need no web build tools.

After changing the CPU implementation, writer or reference revision, rebuild
with the Emscripten SDK environment active. The checked-in assets use
Emscripten 7.0.5, CMake and Ninja.

```bash
emcmake cmake -S contrib/browser -B build/browser -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/browser
cmake --install build/browser --prefix "$PWD/tools/phone/web"
```

For an offline build, give CMake `-DPOS2_REFERENCE_DIR=/path/to/pos2-chip`
at the revision pinned in [CMakeLists.txt](CMakeLists.txt).
Review all three installed files together. Avoid hand-editing generated code.

## Check the result

1. Rebuild the desktop CLI. Run `xchplot2 practice --keep desktop.gplot`.
2. Preview the Pages artifact using the files in [the Pages workflow](../../.github/workflows/pages.yml) over localhost. Choose **Try it now**, then **Save file**. Compare the files with `cmp desktop.gplot practice.gplot`.
3. Run `xchplot2 phone` on a private network. Check the available sizes,
   cancellation and a retry in a mobile browser.

Update the public sample digest only after confirming an intentional
format change against the independent desktop proof checker.
