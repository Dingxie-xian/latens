# Performance measurements

These numbers are preliminary observations, not a universal performance guarantee. They are from a foreground Android benchmark with the screen on and a 1280×720 camera preview. The processing input is an identical **3840×2880 synthetic RAW16** and fixed metadata on each device. The timer starts with RAW and metadata already in memory and ends when linear RGB Float32 is CPU-readable, including necessary GPU synchronization and readback. Camera capture, image-file loading, final encoding, saving and the standard public Kotlin wrapper are outside the timed region.

Each route and scene had two blocks of five runs; the first run in each block was excluded from the warm result, leaving eight samples. AUTO reported `VULKAN_RAW` on these devices. Results are median / P90 in milliseconds; eight samples are insufficient to characterize long-term tail latency.

| Device | Normal scene: CPU | Normal scene: AUTO | Extreme highlights: AUTO |
|---|---:|---:|---:|
| iQOO 11S, Adreno 740 | 234.7 / 240.6 | 240.9 / 254.9 | 224.4 / 249.9 |
| vivo X200s, Mali-G925 | 192.1 / 199.3 | 190.1 / 196.2 | 201.1 / 210.6 |
| realme Neo8, Adreno 829 | 203.4 / 242.0 | 173.9 / 209.2 | 175.3 / 193.5 |

The extreme scene deliberately saturates approximately 25.3% of RAW photosites and is a stress case, not a typical-scene claim. All three phones recorded foreground and active-preview checks before and after each iteration. Sampled thermal status was normal, but continuous CPU/GPU frequency and device load were not captured. The devices had different sampled battery temperatures; each device contributed one complete test session. The benchmark harness and raw run logs are not part of this repository, so the above results cannot yet be independently reproduced from this repository alone.

Real Camera2 capture and AAR integration were separately tested on Xiaomi 13. The cross-device synthetic benchmark does not establish real-image quality, pixel-by-pixel CPU/GPU equivalence, shutter-to-save latency, continuous-use thermal behavior or speedups of each individual v0.2.0 optimization over v0.1.0 on each device.
