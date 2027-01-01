# krnl-example

Vulkan compute examples using [krnl](https://github.com/jlogan03/krnl/tree/jlogan/kosmickrisp):
a basic `y = a*x + b` kernel and CPU/GPU reduction benchmarks.

## Run

Requires Rust 1.95+ and a Vulkan 1.2 device with `shaderFloatControls2` and
signed-zero, infinity, and NaN preservation for the float types in each kernel.
The default executable requires GPU `f64`. The reduction benchmark skips its
`f64` comparison when the device lacks support.

```bash
cargo run
cargo run --release --example two_sum
```

The benchmark compares [TwoSum](https://github.com/deimoscontrols/deimos) with `f32`
and sequential summation with `f64` and [Df32](https://github.com/jlogan03/num-synth).
To include TwoSum with `f16` and sequential summation with `Df16`,
use nightly Rust and a device with shader `f16` support:

```bash
rustup toolchain install nightly-2026-09-25 --profile minimal
cargo +nightly-2026-09-25 run --release --features half --example two_sum
```

## Read the results

Each dataset contains 10 million values. Seeded random values and cancellation
cases expose rounding loss. Half comparisons use the same quantized inputs for
all variants, including the `f64` reference.

- CPU reductions sum chunks with Rayon, then merge partials in chunk order.
  The chunk count is capped by the physical-core and worker counts.
- GPU reductions use three passes with up to `8192 -> 256 -> 1` threads.
  Compensated reductions retain residuals through every pass. TwoSum rounds the
  final result to `f16` or `f32`; Df32 and Df16 return both components.
- Sequential sums use one accumulator per chunk or GPU thread.
  TwoSum uses two compensated accumulators.
- Kernels use `rust_math`. krnl requests subnormal preservation and rounding
  to nearest with ties to even. It checks the two modes independently and
  uses device defaults for unsupported modes across any coupled float widths.
  Subnormal handling can vary by operation and affect small residuals.

Different addition orders can produce different results. Compensation improves
accuracy but does not guarantee exact sums.
Tables report CPU and GPU absolute errors against the `f64` reference, plus
CPU, GPU upload, GPU compute, and GPU download times.

All times average 20 runs. Each GPU variant warms up for three
seconds. GPU compute includes all dispatches and waiting for completion.
Transfers use buffers of `f16`, `f32`, or `f64` inputs; double-float kernels construct
pairs on the GPU. Downloads include both components of double-float results.
Timings exclude device allocation, pipeline creation, input preparation, and warm-up.
CPU timings include allocating and merging partial results.

Set `RUSTFLAGS="-C target-cpu=native"` for host timings that use local CPU features.
Apply it only to the host build, not the kernel compiler. Native CPU `f16`
instructions are not guaranteed.

## Rebuild kernels

The checked-in cache includes all variants. Rebuild it after changing kernels or
dependencies. The krnl fork uses rust-gpu's
[`jlogan/float-controls-intrinsics`](https://github.com/jlogan03/rust-gpu/tree/jlogan/float-controls-intrinsics)
branch, with revisions pinned in the Cargo lockfiles.

Install the matching compiler and its toolchain components. Building SPIRV-Tools
requires a C++ compiler.

```bash
rustup toolchain install nightly-2026-09-25 --profile minimal \
  --component rust-src,rustc-dev,llvm-tools
cargo +nightly-2026-09-25 install --git https://github.com/jlogan03/krnl \
  --branch jlogan/kosmickrisp --locked --features half krnlc
bash compile_kernels.sh
```

Reinstall `krnlc` after updating krnl. The script uses the installed compiler,
which selects its pinned Rust toolchain.

## Test

These tests include GPU checks and require a supported device:

```bash
cargo test --lib --example two_sum
cargo +nightly-2026-09-25 test --features half --lib --example two_sum
```

The GPU subnormal checks are opt-in diagnostics. They assert that the reductions
preserve the smallest positive subnormals. A failure can indicate that the
device flushes subnormals to zero. A pass covers only the operations tested.

```bash
cargo +nightly-2026-09-25 test --locked --features half --lib preserves_subnormals -- --ignored --test-threads=1
```

### macOS

This branch uses statically linked KosmicKrisp on ARM64 macOS 26 or later.
It requires a Metal 4 GPU. The build downloads a prebuilt driver and checks its
SHA-256 checksum. No Mesa build tools, Vulkan loader, or system driver installation
is needed.

Run the tests with:

```sh
rustup toolchain install nightly-2026-09-25 --profile minimal
cargo +nightly-2026-09-25 test --locked --features half \
  --lib --example two_sum -- --test-threads=1 --nocapture
```

For a source build, add `kosmickrisp-static/build-kosmickrisp` to the feature list
and follow [krnl's build instructions](https://github.com/jlogan03/krnl/tree/jlogan/kosmickrisp#installing).

The checked-in kernels need no rebuild for this driver change. The GPU `f64`
test is skipped because Metal does not support `f64`. Use the command above
to test all supported float types. The default executable requires GPU `f64`.
On Mac GPUs that flush `f32` subnormals, the optional `f32` and Df32
preservation diagnostics are expected to fail.

CI builds the macOS tests. GitHub's hosted runners lack Metal 4, so GPU tests
must run on a Mac with a supported GPU.

## License

Licensed under either of

* Apache License, Version 2.0, ([LICENSE-APACHE](LICENSE-APACHE) or http://www.apache.org/licenses/LICENSE-2.0)
* MIT license ([LICENSE-MIT](LICENSE-MIT) or http://opensource.org/licenses/MIT)

at your option.
