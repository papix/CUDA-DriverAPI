# AGENTS.md

Setup, commands, layout and style are in `CONTRIBUTING.md`; read it first.

## Checks

- `perl Build.PL && ./Build && ./Build test` after every change; `author/lint.sh`
  (run `author/lint.sh --fix` to apply perltidy) and `minil test --release`
  before committing.
- GPU tests skip silently without a device. A pass on a machine without a GPU,
  including CI, only proves the module builds.

## Decisions and pitfalls

- English only (the maintainer's decision): code, docs, commit messages, pull
  requests and issues. `author/check-english.pl` (pre-commit hook, `lint.sh`,
  `xt/release-content.t`) flags Japanese text in files and commit messages.
- No experimental Perl features (the maintainer's decision); stable `use v5.40`
  features only.
- `Build.PL`, `META.json`, `README.md` are generated: edit `cpanfile`,
  `minil.toml` or the POD, then `minil build`. Minilla does not copy dotfiles
  into its build directory, so author-test config lives in `xt/` (e.g.
  `xt/perlcriticrc`).
- Work without a stream runs on the legacy default stream: kernel launches,
  `fill` and device copies are async and ordered before the synchronous
  copies from and to Perl data. The XS resolves driver functions with
  `CU_GET_PROC_ADDRESS_LEGACY_STREAM` for this; never define
  `CUDA_API_PER_THREAD_DEFAULT_STREAM`. Streams are created blocking (they
  synchronize with the legacy stream) unless `non_blocking`, so reads without
  a stream still see their results.
- Lifetime with streams: `cuMemFree` and `_host_free` (which synchronizes the
  context first) wait for queued work, so freeing a buffer or host buffer that
  a stream still uses is safe. Do not switch to stream-ordered frees
  (`cuMemFreeAsync`) without tracking the streams that use each buffer:
  non-blocking streams are not ordered with the legacy stream.
- All objects for a device share its primary context, so a sticky kernel error
  breaks every object in the process.
- libcuda is never linked: call driver functions as `CU(cuName)(...)` and add
  any new one to `CU_FUNCTIONS` in the XS, which resolves it with
  `cuGetProcAddress` when the first device object is created. Every entry
  point is resolved at version 12000 and must have its CUDA 12.0 signature in
  `cuda.h`: newer versions can return another ABI under the same name (13.0's
  `cuCtxSynchronize` takes a context); `author/check-driver-abi.pl` (run by
  `author/lint.sh`) checks this against `cudaTypedefs.h`. A function newer
  than CUDA 12.0 (like `cuFuncGetParamInfo`, 12.4) must stay optional, with a
  hand-written typedef, so that the minimum toolkit and driver stay at 12.0.
- Objects belong to the process that created them (`pid`): in a forked child,
  methods croak and releasing calls no driver function.
- The driver loads code lazily: `load` of a broken image succeeds and fails at
  the first `kernel` lookup (`LibraryGetKernel: CUDA_ERROR_INVALID_IMAGE`).
- perltidy skips the generated `Build.PL` and `lib/CUDA/DriverAPI/Constants.pm`
  (from `author/gen-constants.pl`); never reformat them.
- PDL is optional (the maintainer's decision): the same `write_array`/`read_array`
  calls take nested arrays or ndarrays, nothing loads PDL unless an ndarray or
  `as => 'pdl'` is involved (`t/10_without_pdl.t`), and only PDL's Perl API
  (`get_dataref`/`upd_data`) is used, never its C headers.
- v0.0.1 is on CPAN; breaking API changes still happen while the major
  version is 0 (the maintainer's decision), with the version rule below.
  papix/PerCUDA depends on it: record breaking changes in `Changes` and
  migrate PerCUDA alongside them.
- Driver and NVRTC failures die with `CUDA::DriverAPI::Error` objects built by
  `throw_error` in the XS; argument errors are plain `croak` messages. All
  packages of the distribution are in `%Carp::Internal`, so both report the
  caller's line.
- Graphs replay raw pointers: while `Stream->capture` runs,
  `$CUDA::DriverAPI::Graph::KEEP` collects the objects that captured work uses
  (once per object) so the graph keeps them alive, and other streams are
  refused. Every method that queues device work gets its stream handle from
  `Device::_queue($stream, @objects_used)`, which does both; copies from Perl
  data must refuse to run during a capture (their staging memory is gone when
  the call returns). Async copies with a host buffer call `_pending_event` before
  and `_record_pending` after queuing, so host access waits for them.
- Versions are semantic versions in dotted form (`v0.0.1`; the maintainer's
  decision, 2026-12): every module's `$VERSION` is the same string, and
  `minil prepare` bumps them all. Never switch to decimal versions (`0.02`):
  `v0.0.1` numifies to `0.000001`, so the two forms do not compare as they
  read. While the major version is 0 the API may change; bump the minor
  version for a breaking change (label the release pull request
  `tagpr:minor`). Releases go through GitHub Actions (CONTRIBUTING.md,
  "Releasing"): `tagpr.yml` keeps a release pull request open that runs
  `minil prepare` with the next version; merging it tags the release and
  `release.yml` uploads the tarball to PAUSE. Do not run `minil release` by
  hand.
- Releasing a handle drops its owner token at once but its record
  (`allocations`, `libraries`, `resources`) only after the driver call
  succeeded, so `destroy` retries a failed free; during a capture the call is
  deferred (`Device::_release_now_or_later`, `$Graph::DEFERRED`). XS argument
  errors are plain `croak`s: call such XS through `Memory::_at_caller` so they
  name the caller's line.
