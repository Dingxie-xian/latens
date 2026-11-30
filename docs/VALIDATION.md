# Snapshot provenance and validation

This public repository is a clean source snapshot of the locally tagged RAW Pipeline v0.2.0 revision `50380fb1cdd040a2229b320a0c248d8941c21a81`. It does not publish the previous local Git history or private test traces. All implementation, build and original notice files match the [original source manifest](../provenance/SOURCE_MANIFEST-original-v0.2.0.json). For this public distribution, the source README was revised, two historical performance documents were omitted, and supplemental Boost and upstream notices were added. The updated `source/SOURCE_MANIFEST.json` records the resulting public source package.

The measured AAR has SHA-256 `78d695e69f8e2eeba2d6ef6a8b3c44576e2e6ab118d780944cb99cd13f0f9f92`, matching the manifest. A clean offline build of this snapshot with JDK 21, Android SDK 36, NDK 28.2.13676358 and CMake 3.22.1 completed `assembleRelease`, `assembleDebugAndroidTest` and `lintRelease`. Lint reported zero errors and one ChromeOS x86_64 ABI-coverage warning; this release targets ARM64. The compiler also reported warnings in the retained upstream AMaZE source.

The newly built AAR had the same entry names, byte-identical `classes.jar`, the same 18 defined native exports and the same dynamic dependencies as the measured AAR, but its full binary SHA-256 differed. That is a build/package and ABI check, not a new device-output or pixel-parity test. The repository retains the originally measured AAR.

Earlier same-input validation and the separate multi-device benchmark have different scopes. The latter is described in [PERFORMANCE.md](PERFORMANCE.md); its synthetic replay data is not evidence that real capture, image quality or numerical parity have been verified on every Android device.
