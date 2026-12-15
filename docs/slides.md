---
marp: true
theme: default
paginate: true
size: 16:9
title: Evaluating a ROS 2 Multi-Object Tracking Pipeline for Edge Deployment
style: |
  section {
    background: #f7f9fc;
    color: #18243a;
    font-family: "Aptos", "Arial", sans-serif;
    font-size: 23px;
    padding: 48px;
  }
  h1, h2 {
    color: #102a43;
  }
  h1 {
    font-size: 1.65em;
  }
  h2 {
    font-size: 1.25em;
  }
  strong {
    color: #087e8b;
  }
  section::after {
    color: #627d98;
  }
  .lead {
    background: #102a43;
    color: #f7f9fc;
  }
  .lead h1, .lead strong {
    color: #7ee0d2;
  }
  .columns {
    display: flex;
    align-items: flex-start;
    gap: 24px;
  }
  .columns > div {
    flex: 1;
    min-width: 0;
  }
  .columns img {
    display: block;
    width: 100%;
    max-height: 340px;
    object-fit: contain;
  }
  .centered-image {
    text-align: center;
  }
  .centered-image img {
    display: block;
    max-width: 100%;
    height: auto;
    margin: 0 auto;
  }
  .centered-image p {
    text-align: center;
  }
  .takeaway {
    border-left: 5px solid #087e8b;
    background: #e8f4f5;
    padding: 12px 18px;
  }
  .small {
    font-size: 0.78em;
    color: #486581;
  }
---

<!-- _class: lead -->

# Evaluating a ROS 2 Multi-Object Tracking Pipeline for Edge Deployment

<!-- ### Can an edge platform deliver useful tracking — not just faster inference? -->
### Can an edge platform deliver useful object tracking?

**Engineering challenge · Decisions · Evidence**

---

## The challenge: move perception from PC to Jetson

**Reference:** PC with an RTX 3090 24GB. **Target:** Jetson Orin NX 16GB.

The question was not simply *“is the Jetson fast enough?”* A deployed tracker must balance:

- **Responsiveness:** process recent frames quickly.
- **Continuity:** avoid drops that disrupt object identities.
- **Practicality:** fit the workload and power envelope of an edge device.

<div class="takeaway">
  <strong>Engineering tension:</strong> buffering can recover frames, but a live system can become less useful if it processes old ones. Measure latency, drops, and tracking quality together.
</div>

---

## MOT Pipeline Architecture: Modularity via `ComposableNode`

<!-- **MCAP replay → YOLO11n (ONNX) → ByteTrack → ReRun recording** -->

<div class="centered-image">
  <img src="../results/figures/mot_pipeline_diagram.svg" alt="ROS 2 composable detector and tracker pipeline" width="1000">
  <!-- <p class="small">ROS 2 composable detector and tracker pipeline</p> -->
</div>

- **Intra-process Zero-copy:** betewen detector and tracker.
- **Custom message type:** `TimedDetection2DArray` between detector and tracker for end-to-end latency.
- **Detector Input:** KITTI Tracking `(1, 3, 352, 1216)` @ 10 Hz.
- **QoS policy:** Configurable `q_depth` on player-to-detector. Detector-to-tracker uses `SensorDataQoS().keep_last(1)`.

<!-- <div class="takeaway">
  <strong>Decision:</strong> optimize the expensive image-inference path first, and keep downstream detections shallow so the tracker does not accumulate stale work.
</div> -->

---

## Experimental design: vary the choices that can change deployment

| Platform | Test environment |
| :-- | :-- |
| **PC baseline** | Ryzen 9 7950X3D · RTX 3090 · 64 GB · WSL2 Ubuntu 24.04 |
| **Edge target** | Forecr DSBOARD-ORNX · Jetson Orin NX 16GB · `MAXN_SUPER` · JetPack 7.2.1 |

**18 configurations per platform:** `fp32 / fp16` × `1 / 2 / 4` executor threads × `1× / 2× / 3×` replay rate.

- KITTI Tracking sequences replayed from MCAP at given rates.
- ROS 2 / ReRun: latency distributions, callback cadence, and frame drops.
- TrackEval: HOTA, IDF1, MOTP, ID switches, and fragmentations.
- Resource telemetry contextualizes utilization, memory, temperature, and power where available.

<p class="small">Important measurement boundary: reported end-to-end pipeline latency starts at the detector image callback and ends at the tracker callback; MCAP-to-detector delivery time is excluded.</p>

---

## Evaluation Pipeline Architecture: From ReRun Recordings to Plots

<!-- **MCAP replay → YOLO11n (ONNX) → ByteTrack → ReRun recording** -->

<div class="centered-image">
  <img src="../results/figures/evaluation_pipeline_diagram.svg" alt="ROS 2 composable detector and tracker pipeline" width="1000">
  <!-- <p class="small">Evaluation pipeline</p> -->
</div>

- **Apache Hamilton**: orchestrates single-purpose Python scripts / tools
- **MOT Pipeline KPIs:** latencies (callbacks, detector, tracker), frame drops, inter-callback
- **MOT KPIs**: HOTA, IDF1, MOTP, IDSW, Fragments via TrackEval

<!-- <div class="takeaway">
  <strong>Decision:</strong> optimize the expensive image-inference path first, and keep downstream detections shallow so the tracker does not accumulate stale work.
</div> -->

---



## Executor threading: does more concurrency help?

**Hypothesis:** more executor threads might reduce latency and frame drops on Jetson.

<div class="columns">
<div>
  <img src="../results/figures/executor_effect_latency.svg" alt="End-to-end latency by executor thread count">
  <p class="small">End-to-end latency · 1, 2, and 4 threads</p>
</div>
<div>
  <img src="../results/figures/executor_effect_drops.svg" alt="Frame drops by executor thread count">
  <p class="small">Frame drops · no consistent benefit from adding threads</p>
</div>
</div>

- **Observed:** 2 threads generally reduced latency slightly on both platforms. 4 did not improve Jetson latency and
  increased it on PC.
- **Trade-off:** drop counts moved in opposite directions by platform; MOT scores stayed mostly stable.

<div class="takeaway">
  <strong>Decision:</strong> use 2 executor threads for the remaining experiments—a better balance than assuming more concurrency is better.
</div>

---

## Precision: FP16 is a Jetson optimization, not a universal one

**Question:** can half precision improve edge responsiveness without materially changing tracking quality?

<div class="columns">
<div>
  <img src="../results/figures/precision_effect_latency.svg" alt="Latency by precision and platform">
  <p class="small">Latency</p>
</div>
<div>
  <img src="../results/figures/precision_effect_drops.svg" alt="Frame drops by precision and platform">
  <p class="small">Frame drops</p>
</div>
</div>

- Jetson's FP16 model had lower end-to-end latency than FP32; on PC, FP16 latency tails rose instead.
- FP16 produced more frame drops on both platforms.
- MOT metrics changed only slightly; FP32 was marginally ahead on some scores.

<div class="takeaway">
  <strong>Decision:</strong> prefer FP16 as a Jetson candidate, but treat the extra drops as a real trade-off to validate against the application's tolerance.
</div>

---

## Platform comparison: “faster” depends on precision and metric

**Question:** what changes when the same pipeline moves from PC to Jetson?

<div class="columns">
<div>
  <img src="../results/figures/platform_effect_latency.svg" alt="Latency comparison between PC and Jetson at matched precision">
  <p class="small">Latency by platform, at matched precision</p>
</div>
<div>
  <img src="../results/figures/platform_effect_mot.svg" alt="Tracking metrics comparing PC and Jetson">
  <p class="small">Tracking quality metrics</p>
</div>
</div>

- At FP32, Jetson had longer end-to-end latency tails; with FP16, the Jetson tails were shorter than PC's.
- Jetson had better HOTA, IDF1, and MOTP at both precisions in these runs; ID switches and fragmentations were generally
  lower.
- FP32 frame drops were nearly halved on Jetson versus PC; FP16 drop counts were comparable.

<!-- <div class="takeaway">
  <strong>Learning:</strong> platform comparisons need matched precision and multiple KPIs. A single “speed” number hides the deployment trade-offs.
</div> -->

---

## Load: higher replay rates expose different failure modes

**Test:** increase replay from 10 Hz to 20 Hz and 30 Hz using FP32, the higher-latency model.

<div class="columns">
<div>
  <img src="../results/figures/load_effect_drops.svg" alt="Frame drops by replay rate and platform">
  <p class="small">Frame drops rise with rate on Jetson; PC drops peak at 2×.</p>
</div>
<div>
  <img src="../results/figures/load_platform_inference_boxplot.svg" alt="Inference latency distributions at increasing replay rates">
  <p class="small">Inference latency is steadier on Jetson; PC spread grows with rate.</p>
</div>
</div>

- At 3× replay, the input is **30 frames/s**; Jetson detector p95 latency was about **35 ms**, close to the throughput
  limit.
- MOT metrics were largely stable as rate increased, with slight HOTA and IDF1 declines on Jetson.
- Jetson power draw rose with replay rate; FP16 used slightly less power overall.

<!-- <div class="takeaway">
  <strong>Decision:</strong> do not infer sustainable real-time capacity from average latency alone. Track tail latency and drops at the intended operating rate.
</div> -->
---

## Load: Higher replay rates draw more power

<div class="centered-image">
  <img src="../results/figures/jetson_power_distribution_2_threads.svg" alt="Power draw w/ 2 threads for increasing replay rates.">
  <!-- <p class="small">Power draw w/ 2 threads for increasing replay rates.</p> -->
</div>

<!-- <div class="takeaway">
  <strong>Decision:</strong> do not infer sustainable real-time capacity from average latency alone. Track tail latency and drops at the intended operating rate.
</div> -->

---

## Engineering conclusion: what would I deploy first?

### Starting candidate

**Jetson Orin NX · YOLO11n FP16 · 2 executor threads**

- FP16 improved Jetson latency, with only minor observed MOT-score changes.
- Two threads were the most balanced choice; four offered no consistent gain.
- Keep the detector-to-tracker hand-off shallow (`keep_last(1)`) to favor fresh detections.
- Set replay/input queue depth to the use case: in the sequence-0019 repeat test, depth 10/20 recovered more startup frames, but the live-system freshness budget must decide how much buffering is acceptable.

<div class="takeaway">
  <strong>Operational guardrail:</strong> validate frame-drop rate and tracking quality under the target scene and load before treating this as a production configuration.
</div>

---

## What this benchmark does not establish

- **Not a live-camera test:** MCAP replay does not measure sensor transport or total sensor-to-track latency.
<!-- - **Not every deployment environment:** one PC setup and one Orin NX / software stack were tested; resource telemetry differs by platform. -->
- **Not a full system test:** other components may affect real-time performance.
<!-- - **Not a universal workload:** KITTI Tracking is the evidence base; scene density, motion, and camera conditions may change results. -->
- **Not a sustained thermal qualification:** the reported runs do not establish long-duration behavior across all power and ambient conditions.


### Next steps

<!-- Measure sensor-to-track latency with the target camera; run sustained thermal/power tests; validate representative scenes and queue-depth policy; repeat on the exact production software stack. -->

Test heavily quantized INT8 detector for latency and accuracy trade-offs.

<div class="takeaway">
  <strong>Takeaway:</strong> this is a measured starting point for edge deployment—not proof that every ROS 2 MOT workload will meet its real-time target.
</div>
