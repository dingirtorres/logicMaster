# LogicMaster — Algorithmic Trading & Financial Time-Series Ecosystem

## Overview
LogicMaster is a solo-built Python ecosystem for financial time-series data processing, feature engineering, statistical evaluation, backtesting, and live/simulated execution (validated on cryptocurrency markets via Bybit and designed with an asset-agnostic core).

This public repository is an **architectural and prototyping snapshot**—not a production release. The codebase reflects earlier iterations from roughly six months ago (the broader ecosystem has since evolved across multiple series and sprints up to `12 r`), containing prototype trade-offs, hardcoded values, and intentional omissions where proprietary models, custom kernels, and full production modules are kept private.

## Engineering Context & Development Approach
- **Solo end-to-end build:** Developed independently over ~14–17 months (~9,000 development hours) across custom data ingestion, indicator calculation, simulation, and GUI layers in Python.
- **Explicit prototype vs. production boundaries:** Published modules represent historical snapshots (`12 A` series) meant to show system structure and data flow rather than final hardened code.
- **Verification & numerical rigor:** Modules are validated through standalone parity checks, reference comparisons, edge-case stress scripts, and explicit documentation of known limitations rather than treating prototypes as finished.

## Indicator Library (`LogicMasterIndicators_12_A_0T.py`)
This module belongs to the `12 A` series (iteration `0T`), from a period when the indicator layer was iterating through `12 A..Z` and subsequent sprints (`12 b`, `12 c`, `12 d`...) toward `12 r`.

- **What is included here:**
  - A truncated subset of indicator classes (such as `SMA`, `EMA`, `DEMA`, `TEMA`, and `BollingerBands`) supporting both full-series (`calculate_series`) and latest-bar (`calculate`) evaluation.
  - `ResamplerCache` using `LRUCache` and `threading.Lock` to reuse resampled timeframes (`1min`, `15min`, `1h`, etc.) and keep millisecond `int64` index alignment.
  - Value sanitization (`_sanitize_value` / `_sanitize_dict`) to handle `NaN`/`Inf` values and round floats for clean serialization (such as JSONL).
  - Selective `numba` acceleration (`rolling_mean_abs_dev`) and error-handling wrappers so single-indicator errors do not crash the orchestration flow.
- **What is intentionally omitted:**
  - This snapshot contains only a fraction of the full ~97-class library, leaving out ~40–50 proprietary classes (including trend kinematics/accelerations, linear regressions, probability dispersion, and logarithmic angles) as well as later sprint improvements.
- **Known issues in this snapshot (unfixed in this version):**
  - **Version label mismatch:** The file is named `LogicMasterIndicators_12_A_0T.py`, while an older header comment references `A7`.
  - **Index/dtype fallback risk:** `_align_to_index` includes a fallback path oriented toward DataFrame column handling even when `Series` inputs are passed, and can return an empty structure on incompatible dtypes.
  - **Output & decorator alignment:** Multi-output indicators and wrapper decorators require strict consistency between `output_keys`, returned shapes, and error-fallback signatures across all classes.
 



## Pipeline Orchestrator (`main_controller_v15.py`)
`MainController` (`v15`) is the PyQt6-based orchestrator coordinating data ingestion, indicator calculation/warmup, GEX/orderbook updates, and presentation/UI mediation.

- **What is illustrated here:**
  - Single-session async I/O design: one dedicated daemon `asyncio` event loop and shared `BybitHttpClient` / `aiohttp` session for initial loads and periodic polling (`QTimer`), with ordered shutdown (`stop()`).
  - Separation of concerns across components: delegates GEX math (`GexCalculator`), buffer/option persistence (`MarketBufferHandler`), visual styling (`PresentationManager`), and Y-range/zoom/widget lifecycle (`UIController`).
  - Support for parallel warmup (`WarmupPoolManager`), indicator calculation (`CalculusManager`), and multiple operational modes (pure calculator, analytical signal assistant, and copilot/auto-trade flags).
- **Known issues in this snapshot (unfixed in this version):**
  - **Multi-state flag complexity:** Several warmup, sidecar, token-readiness, and mode flags interact across threads, processes, and Qt timers, making edge-case transitions sensitive.
  - **Legacy & transition code:** Retains legacy rendering imports alongside newer indicator presentation modules and default configuration constants.
  - **Teardown & child-process handling:** Combines background `asyncio` execution, `multiprocessing` queues, Qt timers, and `atexit` child cleanup (`_kill_children`), leaving edge cases around abrupt stops or partial initialization.
 

## Indicator Calculation Process (`calculus_manager.py`)
`CalculusManager` (V1) runs as an independent `multiprocessing.Process` that isolates per-token indicator calculation state (`_CalculusContext`) and streams results back to `MainController`.

- **What is illustrated here:**
  - Separation of control and data channels: a `multiprocessing.Queue` for administrative commands (`WARMUP`, `RESET`, `ADD_TOKEN`, `REMOVE_TOKEN`, `SHUTDOWN`, `RECONFIG`) and a bidirectional `Pipe` for ticks, ACKs, status/error messages, and tensor slices.
  - Per-token rolling tensor (`_CalculusContext`): maintains a fixed-length `float64` NumPy ring buffer, `int64` timestamps, dynamic column mapping/expansion, and `output_key` → `base_name` grouping for single- and multi-output indicators.
  - Throttled warmup & incremental updates: supports batch warmup with configurable burst pacing (`pausa_cada_n_velas`, `pausa_ms`) alongside tick-by-tick updates.
- **Known issues in this snapshot (unfixed in this version):**
  - **V1 transport & allocation trade-offs:** Designed first to validate connectivity and message flow rather than maximize zero-copy throughput; `get_tensor_slice` builds Python lists with padding for `Pipe` transfer, and `_expand_tensor` reallocates via `np.hstack` when new keys arrive.
  - **Early multi-token & lifecycle scope:** V1 focuses on a single active token with multi-token hooks in place, and relies on disciplined ordering across `control_queue`, `stop_event`, and `Pipe` handling.
  - **Engine state coupling:** Relies on `LogicMaster` exposing `active_indicators` metadata, and `reset()` clears the circular tensor without resetting internal engine state.
<img width="574" height="981" alt="Captura desde 2026-12-13 17-41-39" src="https://github.com/user-attachments/assets/88d0082a-bcca-4955-87a5-94ae0f1849e8" />
<img width="574" height="981" alt="Captura desde 2026-12-13 17-41-39" src="https://github.com/user-attachments/assets/2539e48d-7ada-45b1-977c-167940f51eb3" />




  ## Liquidity & Gamma UI Controller (`ui_controller.py`)
`UIController` mediates between `MainController` and the active liquidity/gamma visualization (`LiquidityContainer` in `FULL` mode or `LiquidityDistributionCanvas` in `LIGHT` mode).

- **What is illustrated here:**
  - Binary canvas instantiation (`FULL` vs. `LIGHT`) without hiding unused panels via visibility toggles.
  - Dynamic Y-range calculation (`1.5%` padding) pivoting across option strikes, orderbook levels, and current price fallback, while guarding user manual zoom (`_manual_zoom_active`).
  - Canvas teardown/reattachment (`destroy_canvas` / `attach_canvas`), price-line color propagation, and a `QTimer` parent-PID sentinel (`os.kill(pid, 0)`) with a two-stage `hard_shutdown` fallback.
- **Known issues in this snapshot (unfixed in this version):**
  - **Pragmatic widget coupling:** Designed first to get end-to-end canvas behavior working; `LIGHT` mode accesses underlying `ViewBox` instances and `_last_book_max` directly.
  - **Inline coercion & state resets:** `calculate_y_range` converts numeric fields inline without per-item error isolation, and range resets clear `_manual_zoom_active`.
  - **Hard process exit path:** Sentinel TTL expiration calls `os._exit(0)` to guarantee memory release, skipping normal Python teardown if reached.
 
- ## Parallel Warmup Manager (`warmup_pool_manager.py`)
`WarmupPoolManager` coordinates parallel historical indicator warmup across tokens using a `QThread` manager, worker processes, and raw-byte `Pipe` transfers (`send_bytes`) for `MainController`.

- **What is illustrated here:**
  - RAM-aware worker sizing & canary calibration: `_calibrate_worker` measures RSS memory delta on a sample slice so `_calculate_safe_workers` balances available memory and P-core count.
  - Linux P-core topology detection & CPU affinity: inspects `/sys/devices/system/cpu/.../topology/core_type` (with physical-core fallback) and pins workers via `os.sched_setaffinity`.
  - Low-overhead tensor transport: sends a small metadata dictionary followed by raw `float64` tensor bytes and `int64` timestamp bytes (`tobytes()` / `send_bytes`) without pickling large arrays, exposing `pop_tensor(token_id)` and Qt progress/completion signals.
- **Known issues in this snapshot (unfixed in this version):**
  - **Dynamic imports & OS specificity:** Workers dynamically load `LogicMaster` via `importlib.util` and use Linux-specific core topology and affinity APIs.
  - **First-cache key inference & framing order:** Builds `output_keys` from `all_caches[0]` and relies on exact ordering between the metadata `send` and subsequent `send_bytes` frames.
  - **Hybrid thread/process lifecycle:** Coordinates Qt signals, standard/multiprocessing queues, and worker processes, requiring careful handling on errors or early stops.
 

  ## Research, Auditing & Simulation Tooling (Visuals & Ecosystem Context)
Beyond the public prototype modules in this repository, the broader LogicMaster ecosystem includes dedicated PyQt6 desktop tools for pattern/directional analysis, indicator parity auditing, clustering, and portfolio simulation. Most of these standalone tools are kept private/local; selected screenshots are included to illustrate the analytical workflow.

- **What these tools cover in the wider ecosystem:**
  - **Directional & temporal pattern analysis:** Custom studies evaluating directional alignment, percentage movement, time offsets, and multi-mode comparison coefficients across labeled series.
  - **Indicator auditing & stability checks:** Side-by-side comparison of indicator implementations/libraries and oscillator behavior to inspect numerical differences and lead/lag timing before committing changes.
  - **Feature relevance, truncation & clustering:** Early-stage filtering/truncation (such as minimum directional move and pullback thresholds / Z-score filtering), statistical feature scoring, and trajectory clustering (`LogicMasterQuant`).
  - **Strategy & portfolio evaluation:** Multi-strategy portfolio/position-sizing comparisons and run-level profile rankings (`backtesterGamma_8` and related simulation/metrics views).
- **Repository boundary:**
  - Screenshots are provided as visual context of the research and validation workflow; they do not imply that all underlying research apps or full production modules are published in this repository.<img width="1920" height="1080" alt="Captura desde 2026-12-12 05-08-43" src="https://github.com/user-attachments/assets/16ebd0a8-07ef-484b-bc92-d8b9236e78aa" />
<img width="1920" height="1080" alt="Captura desde 2026-12-13 23-52-15" src="https://github.com/user-attachments/assets/78db0f1d-5cff-46a0-aac2-4224a1444877" />
<img width="1920" height="1080" alt="Captura desde 2026-12-06 04-52-51" src="https://github.com/user-attachments/assets/767101fc-f1ca-40b5-ba1b-afd228c31456" />
<img width="1920" height="1080" alt="Captura desde 2026-11-23 01-00-12" src="https://github.com/user-attachments/assets/ad3de68a-cf28-4fe9-ab20-d306464038a4" />
<img width="1920" height="1080" alt="Captura desde 2026-11-22 11-17-45" src="https://github.com/user-attachments/assets/4a13b9e8-166b-47b8-b3ed-3c0b97efc0b0" />
## Research, Auditing & Simulation Tooling (Visuals & Ecosystem Context)
Beyond the public prototype modules in this repository, the broader LogicMaster ecosystem includes dedicated PyQt6 desktop tools for pattern/directional analysis, indicator parity auditing, clustering, and portfolio simulation. Most of these standalone tools are kept private/local; selected screenshots are included to illustrate the analytical workflow.

- **What these tools cover in the wider ecosystem:**
  - **Directional & temporal pattern analysis:** Custom studies evaluating directional alignment, percentage movement, time offsets, and multi-mode comparison coefficients across labeled series.
  - **Indicator auditing & stability checks:** Side-by-side comparison of indicator implementations/libraries and oscillator behavior to inspect numerical differences and lead/lag timing before committing changes.
  - **Feature relevance, truncation & clustering:** Early-stage filtering/truncation (such as minimum directional move and pullback thresholds / Z-score filtering), statistical feature scoring, and trajectory clustering (`LogicMasterQuant`).
  - **Strategy & portfolio evaluation:** Multi-strategy portfolio/position-sizing comparisons and run-level profile rankings (`backtesterGamma_8` and related simulation/metrics views).
- **Repository boundary:**
  - Screenshots are provided as visual context of the research and validation workflow; they do not imply that all underlying research apps or full production modules are published in this repository.
