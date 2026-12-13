---
permalink: /projects/
title: "Projects"
---

- [WikiPulse: real-time event detection from Wikipedia edits](#wikipulse)
- [Binary analysis and modernization of a legacy Win32 application](#binary-analysis)
- [GPU-accelerated NTT and SumCheck prover in JAX](#ntt-sumcheck)
- [Variable Arithmetic Core, a pipelined accelerator](#vac)
- [Robust quadruped locomotion with deep reinforcement learning](#quadruped)

---

<h2 id="wikipulse">WikiPulse: Real-Time Event Detection from Wikipedia Edit Streams</h2>

*October 2026 – December 2026 · NYU CS-GY 6513 Big Data · Team of four*

**Objective.** Test whether bursts of collaborative editing on Wikipedia can serve as an early, language-aware signal that a real-world event is under way.

**Methodology.** A collector feeds the live Wikimedia edit stream (English, Spanish, German and French) through Kafka into a Spark Structured Streaming job. The job counts edits and distinct human editors per article in 15-minute sliding windows and raises an alert when activity is far above that topic's baseline. Evaluation used historical replay, Wikipedia's Current Events portal as ground truth, a simple edit-count baseline and a hand-labeling study.

**My contribution (Insights Analyst).** I owned the analysis, labeling and reporting workstream: I built reproducible, unit-tested analyses of alert behavior (event category, cross-language lead and lag, country) and authored the technical report.

**Technologies.** Python, Spark Structured Streaming, Kafka, statistical evaluation

**Results (team system).**

- On a 15-day backtest, the detector found 5.0% of detectable portal articles (26 of 518), compared with 1.5% for an edit-count rule at a similar alert volume.
- On the live run, median alert delay was 6.4 minutes.
- Precision was low: 18.6% of 70 judged alerts were real events, and 16% of 31 in a later check with revert filtering on.
- Only 7.5% of portal-listed events drew at least three edits within 15 minutes, which tightly bounds the recall of any burst-based detector.
- Ignoring revert-like edits reduced alert volume from 132.6 to 41.8 topics per day in a parameter sweep.

<figure class="project-figure">
  <img src="{{ '/images/projects/wikipulse-mockup.svg' | relative_url }}" alt="Diagram of the WikiPulse pipeline from the Wikimedia edit stream through Kafka, Spark and MongoDB to a web page, with an illustrative story ranking and measured results" width="960">
  <figcaption>Team system: data pipeline, an illustrative view of the ranked-story page (placeholder data, not a screenshot) and measured results.</figcaption>
</figure>

---

<h2 id="binary-analysis">Binary Analysis and Modernization of a Legacy Win32 Application</h2>

*May 2026 – September 2026 · Independent software-preservation project*

**Objective.** Restore a 2004 Win32 application, protected by an encrypted runtime packer, that crashed on modern Windows.

**Methodology.** Because the packed binary could not be analyzed statically, I captured a memory dump with Scylla after the program had decrypted itself, repaired its headers and rebuilt its import table. I then combined static analysis of decompiled code in Ghidra with dynamic debugging in x32dbg: stepping to each crash point, tracing the data that led to it and comparing values across initialization steps to find globals holding stale state.

**My contribution.** This was an individual project. I fixed the faults with binary patches and code caves, and wrote a C++ DLL proxy that resolves the imports Scylla could not recover and redirects DirectDraw calls to the correct libraries. I also used local LLMs (DeepSeek through Ollama) to summarize decompiled code and help analyze complex execution flow.

**Technologies.** C++, Ghidra, x32dbg, Scylla, DirectDraw, Ollama

**Results.** The application runs on modern Windows.

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-ghidra-buffer-write.png' | relative_url }}" alt="Ghidra disassembly and decompiler views highlighting a pointer write after an audio buffer allocation" width="1583">
  <figcaption>Ghidra: following an audio buffer allocation to the instruction that stores its pointer.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-ghidra-audio-timer.png' | relative_url }}" alt="Decompiled audio timer initialization function with descriptive function names" width="789">
  <figcaption>Decompiled audio initialization routine, with functions renamed to reflect their recovered purpose.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-memory-dump-success.png' | relative_url }}" alt="x32dbg hex dump of a memory region captured during a successful run" width="716">
  <figcaption>x32dbg memory snapshot from a successful run.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-memory-dump-failure.png' | relative_url }}" alt="x32dbg hex dump of the same memory region captured during a failing run" width="701">
  <figcaption>The same region from a failing run, used to compare program state and isolate stale data.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-x32dbg-directdraw-patch.png' | relative_url }}" alt="x32dbg listing with patched push and nop instructions before a DirectDrawCreate call" width="962">
  <figcaption>Patched instructions (highlighted in red) ahead of the <code>DirectDrawCreate</code> call.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-code-cave-jump.png' | relative_url }}" alt="x32dbg listing where an instruction was replaced by a jump to a code cave" width="646">
  <figcaption>Code cave, part 1: a jump redirects execution to unused space in the binary.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/binary-analysis-code-cave-body.png' | relative_url }}" alt="x32dbg listing of new instructions in the code cave followed by a jump back" width="691">
  <figcaption>Code cave, part 2: the added instructions set new values, including 640 × 480 dimensions, then jump back. This exploratory patch was not strictly required for the final fix.</figcaption>
</figure>

---

<h2 id="ntt-sumcheck">GPU-Accelerated NTT and SumCheck Prover for Zero-Knowledge Proof Workloads</h2>

*January 2026 – May 2026 · NYU ECE-GY 9413 Parallel and Customized Computer Architecture · Individual final project*

**Objective.** Implement and optimize two core zero-knowledge proof computations on a GPU: the negacyclic Number Theoretic Transform (NTT) and the SumCheck prover.

**Methodology.** For the NTT, I implemented a Cooley–Tukey decimation-in-time schedule, fused all butterfly stages into one JIT-compiled kernel with the modulus as a compile-time constant, and cached compiled kernels. For SumCheck, I used Montgomery multiplication and linear extrapolation so that round evaluations need no repeated table updates. Each optimization was benchmarked against my baseline and kept only if it helped.

**My contribution.** The course supplied function templates and a benchmark; I completed both implementations and chose and tested the optimizations, using AI tools for debugging help, JAX integration and optimization ideas. I also critiqued two to three architecture research papers each week (for example TPU, TRIPS, SHARP and zkPHIRE).

**Technologies.** Python, JAX, XLA/JIT, NVIDIA RTX 4060 (WSL2)

**Results.**

- All required correctness tests passed.
- NTT throughput peaked at 1,259 Mcoeff/s (size 2<sup>17</sup>, batch 32). At size 2<sup>20</sup> and batch 4, the GPU was 8.6× faster than the CPU, while small transforms ran faster on the CPU because of GPU launch overhead.
- SumCheck throughput reached 410 Mpts/s at size 2<sup>20</sup>.
- Montgomery, Barrett and `fori_loop` variants of the NTT, and a pre-split variant of SumCheck, were rejected after benchmarking.
- I hypothesize that L2 cache residency explains the NTT throughput drop beyond size 2<sup>17</sup>.

<figure class="project-figure">
  <img src="{{ '/images/projects/ntt-gpu-latency-heatmap.png' | relative_url }}" alt="Heatmap of median NTT latency by transform size and batch size" width="936">
  <figcaption>NTT median latency (ms) on the RTX 4060 across transform sizes 2<sup>8</sup> to 2<sup>20</sup> and batch sizes 1 to 32.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/ntt-gpu-throughput-heatmap.png' | relative_url }}" alt="Heatmap of NTT throughput by transform size and batch size" width="958">
  <figcaption>NTT throughput (Mcoeff/s) over the same sweep, peaking at size 2<sup>17</sup> and batch 32.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/sumcheck-latency-throughput-vs-size.png' | relative_url }}" alt="Line charts of SumCheck latency and throughput against problem size for four expressions" width="1411">
  <figcaption>SumCheck latency and throughput against problem size for four expressions.</figcaption>
</figure>

<figure class="project-figure">
  <img src="{{ '/images/projects/sumcheck-runtime-by-expression.png' | relative_url }}" alt="Grouped bar chart of SumCheck median runtime by expression and problem size" width="1412">
  <figcaption>SumCheck median runtime by expression at three problem sizes.</figcaption>
</figure>

---

<h2 id="vac">Variable Arithmetic Core (VAC)</h2>

*March 2026 – May 2026 · NYU ECE-GY 9463 Advanced Hardware Design · Individual project*

**Objective.** Design a reconfigurable hardware accelerator that evaluates the cubic polynomial *Ax*³ + *Bx*² + *Cx* + *D* at one sample per clock cycle.

**Methodology.** A four-stage pipeline in SystemVerilog combines an AXI4-Lite register bank for runtime coefficients, a power engine, a weighted accumulator and an output formatter. Verification used a self-checking testbench driven by test vectors from a Python golden model.

**My contribution.** I developed the core, retaining full 64-bit intermediate precision to prevent double-truncation errors, integrated an AXI4-Lite slave register bank with atomic write handshaking, and produced saturated and wrap-around results simultaneously for overflow diagnosis.

**Technologies.** SystemVerilog, AXI4-Lite, AXI4-Stream, Python

**Results.** A fully pipelined design with single-cycle throughput and four-cycle latency. It used 609 LUTs (1.14%), 393 flip-flops (0.37%) and 29 DSP48E1 blocks (13.18%) of the target FPGA.

<figure class="project-figure">
  <img src="{{ '/images/projects/vac-fpga-device-placement.png' | relative_url }}" alt="Vivado device view with the placed VAC logic clustered in one clock region" width="496">
  <figcaption>Vivado device view of the placed design, with its logic (cyan) in one clock region.</figcaption>
</figure>

---

<h2 id="quadruped">Robust Quadruped Locomotion via Deep Reinforcement Learning</h2>

*November 2025 – December 2025 · NYU ROB-GY 6323 Reinforcement Learning and Optimal Control · Team of two*

**Objective.** Train a Unitree Go2 robot in simulation to track velocity commands in any direction with a stable gait that is robust to actuator imperfections.

**Methodology.** Starting from a minimal course baseline, we trained a policy with PPO across 4,096 parallel environments in Isaac Lab, improving it through reward shaping and domain randomization and monitoring per-term rewards and termination causes in TensorBoard.

**Contributions (with my teammate).**

- Rewards for posture, foot clearance, action smoothness and torque regularization
- A Raibert-heuristic trot gait reward on a 3 Hz contact schedule
- Per-episode randomization of actuator friction (stiction 0–2.5, viscous 0–0.3) to model sim-to-real gaps

**Technologies.** Isaac Lab, PPO (RSL-RL), PyTorch, TensorBoard, Unitree Go2

<figure class="project-figure">
  <video controls muted playsinline preload="metadata" width="1280" height="720" poster="{{ '/assets/videos/quadruped_flat_terrain_poster.jpg' | relative_url }}">
    <source src="{{ '/assets/videos/quadruped_flat_terrain_vid.mp4' | relative_url }}" type="video/mp4">
    Your browser does not support embedded video. <a href="{{ '/assets/videos/quadruped_flat_terrain_vid.mp4' | relative_url }}">Download the video</a>.
  </video>
  <figcaption>Trained policy rollout on flat terrain in Isaac Lab: simulated Go2 robots following velocity commands (green arrows: commanded velocity; blue: actual).</figcaption>
</figure>
