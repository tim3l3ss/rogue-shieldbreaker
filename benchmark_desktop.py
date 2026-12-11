import argparse
import csv
import gc
import glob
import json
import os
import pty
import re
import select
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F
from ultralytics import YOLO
from ultralytics.cfg import DEFAULT_CFG

# ==============================================================================
# CONFIGURATION FOR JETSON ORIN NANO SUPER 8GB (AMPERE, 67 SPARSE / 33 DENSE INT8 TOPS)
# ==============================================================================
DATA_YAML = "pea_plants.yaml"
EXPORT_DIR = Path("exported_for_jetson")
ENGINE_DIR = Path("trt_engines_orin_super")
TIMING_CACHE_FILE = ENGINE_DIR / "trt_timing.cache"
TEST_IMG_DIR = Path("dataset/images/test")
OUTPUT_CSV = "jetson_orin_nano_super_thesis_benchmark.csv"

DEFAULT_MODELS = [
    "yolo11n",
    "yolo11s",
    "yolo11m",
    "yolo26n",
    "yolo26s",
    "yolo26m",
    "yolo26n_kd",
    "yolo26s_pruned_kd",
]
DEFAULT_PRECISIONS = ["FP16", "INT8"]

INFER_IMGSZ = (960, 1280)   # (H, W) 4:3 aspect ratio for 1320x989 source images
CALIB_SPLIT = "val"         # INT8 PTQ calibration split (never calibrate on test!)
EVAL_SPLIT = "test"         # Held-out evaluation split matching desktop benchmark
TRT_WORKSPACE_GIB = 2       # Safe default inside 8 GB unified LPDDR5 alongside RAM frames
WARMUP_FRAMES = 40
BENCHMARK_FRAMES = 300
MIN_RAW_TELEMETRY_SEC = 3.0 # Ensures >= 30 tegrastats samples when Raw/Opt FPS is very high
MAX_RAM_IMAGES = 194        # Pre-load test frames into 8 GB LPDDR5 to remove storage I/O
COOLDOWN_SEC = 10
CPU_THREADS = 6             # 6-core Arm Cortex-A78AE


def configure_orin_runtime(lock_clocks=False):
    """Pin CPU threads to 6 Cortex-A78AE cores and inspect/lock Jetson power mode."""
    n_cores = min(CPU_THREADS, os.cpu_count() or CPU_THREADS)
    cv2.setNumThreads(n_cores)
    torch.set_num_threads(n_cores)

    nvp_mode = "Unknown"
    try:
        out = subprocess.check_output(["nvpmodel", "-q"], stderr=subprocess.STDOUT)
        lines = [ln.strip() for ln in out.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
        for ln in lines:
            if "NV Power Mode:" in ln:
                nvp_mode = ln.split(":", 1)[1].strip()
                break
        if nvp_mode == "Unknown" and lines:
            nvp_mode = lines[0].replace("NV Power Mode:", "").strip()
    except Exception:
        pass

    if lock_clocks:
        if os.geteuid() == 0:
            try:
                subprocess.check_call(["jetson_clocks"])
                print("[Perf] jetson_clocks enabled (clocks locked to mode ceiling).")
            except Exception as exc:
                print(f"[Perf] Warning: failed to run jetson_clocks: {exc}")
        elif shutil.which("sudo") and subprocess.call(["sudo", "-n", "true"], stderr=subprocess.DEVNULL) == 0:
            try:
                subprocess.check_call(["sudo", "-n", "jetson_clocks"])
                print("[Perf] jetson_clocks enabled via passwordless sudo.")
            except Exception as exc:
                print(f"[Perf] Warning: failed to run sudo jetson_clocks: {exc}")
        else:
            print("[Perf] Run with 'sudo -E python3 ... --jetson-clocks' to lock clocks.")
    else:
        print("[Perf] Note: clocks are not locked; pass --jetson-clocks for repeatable TRT tactic profiling and FPS.")

    return nvp_mode


class TegrastatsMonitor:
    """
    Real-time Jetson Orin Nano Super telemetry parser using native `tegrastats`.
    Collects instantaneous INA3221 rail watts, GPU/CPU/EMC loads, RAM, and thermals.
    """

    _RE_RAM = re.compile(r"RAM\s+(\d+)/(\d+)MB")
    _RE_CPU = re.compile(r"CPU\s+\[([^\]]+)\]")
    _RE_CPU_CORE = re.compile(r"(\d+)%@\d+")
    _RE_EMC = re.compile(r"EMC_FREQ\s+(\d+)%@(\d+)")
    _RE_GR3D = re.compile(r"GR3D_FREQ\s+(\d+)%(?:@\[?(\d+))?")
    _RE_VDD_IN = re.compile(r"VDD_IN\s+(\d+)mW/(\d+)mW")
    _RE_VDD_COMP = re.compile(r"VDD_CPU_GPU_CV\s+(\d+)mW/(\d+)mW")
    _RE_VDD_SOC = re.compile(r"VDD_SOC\s+(\d+)mW/(\d+)mW")
    _RE_GPU_TEMP = re.compile(r"\bgpu@(-?\d+(?:\.\d+)?)C", re.IGNORECASE)
    _RE_TJ_TEMP = re.compile(r"\btj@(-?\d+(?:\.\d+)?)C", re.IGNORECASE)

    def __init__(self, interval_ms=100):
        self.interval_ms = int(interval_ms)
        self._proc = None
        self._master_fd = None
        self._running = False
        self._thread = None
        self._use_sudo = self._can_use_sudo()
        self.reset()

    @staticmethod
    def _can_use_sudo():
        if os.geteuid() == 0:
            return False
        return (
            shutil.which("sudo") is not None
            and subprocess.call(["sudo", "-n", "true"], stderr=subprocess.DEVNULL) == 0
        )

    def reset(self):
        self.vdd_in_w = []
        self.vdd_comp_w = []
        self.vdd_soc_w = []
        self.gpu_loads = []
        self.gpu_freqs = []
        self.cpu_loads = []
        self.emc_loads = []
        self.ram_used_mb = []
        self.gpu_temps_c = []
        self.tj_temps_c = []

    def _parse_line(self, line):
        m = self._RE_RAM.search(line)
        if m:
            self.ram_used_mb.append(float(m.group(1)))

        m = self._RE_CPU.search(line)
        if m:
            cores = [float(x) for x in self._RE_CPU_CORE.findall(m.group(1))]
            if cores:
                self.cpu_loads.append(sum(cores) / len(cores))

        m = self._RE_EMC.search(line)
        if m:
            self.emc_loads.append(float(m.group(1)))

        m = self._RE_GR3D.search(line)
        if m:
            self.gpu_loads.append(float(m.group(1)))
            if m.group(2) is not None and float(m.group(2)) > 0:
                self.gpu_freqs.append(float(m.group(2)))

        m = self._RE_VDD_IN.search(line)
        if m:
            self.vdd_in_w.append(float(m.group(1)) / 1000.0)

        m = self._RE_VDD_COMP.search(line)
        if m:
            self.vdd_comp_w.append(float(m.group(1)) / 1000.0)

        m = self._RE_VDD_SOC.search(line)
        if m:
            self.vdd_soc_w.append(float(m.group(1)) / 1000.0)

        m = self._RE_GPU_TEMP.search(line)
        if m:
            t = float(m.group(1))
            if t > -100.0:
                self.gpu_temps_c.append(t)

        m = self._RE_TJ_TEMP.search(line)
        if m:
            t = float(m.group(1))
            if t > -100.0:
                self.tj_temps_c.append(t)

    def _reader_loop(self):
        buf = ""
        while self._running and self._master_fd is not None:
            try:
                rlist, _, _ = select.select([self._master_fd], [], [], 0.2)
                if not rlist:
                    continue
                chunk = os.read(self._master_fd, 4096)
                if not chunk:
                    break
                buf += chunk.decode("utf-8", errors="ignore")
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    line = line.strip()
                    if line:
                        self._parse_line(line)
            except OSError:
                break

    def start(self):
        self.reset()
        cmd = ["tegrastats", "--interval", str(self.interval_ms)]
        if self._use_sudo:
            cmd = ["sudo", "-n"] + cmd

        master_fd, slave_fd = pty.openpty()
        self._master_fd = master_fd
        self._proc = subprocess.Popen(
            cmd,
            stdout=slave_fd,
            stderr=subprocess.DEVNULL,
            close_fds=True,
        )
        os.close(slave_fd)

        self._running = True
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._proc is not None:
            try:
                if self._use_sudo:
                    subprocess.call(
                        ["sudo", "-n", "kill", "-TERM", str(self._proc.pid)],
                        stderr=subprocess.DEVNULL,
                    )
                else:
                    self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

        if self._master_fd is not None:
            try:
                os.close(self._master_fd)
            except OSError:
                pass
            self._master_fd = None

        avg_vdd_in = float(np.mean(self.vdd_in_w)) if self.vdd_in_w else 0.0
        peak_vdd_in = float(np.max(self.vdd_in_w)) if self.vdd_in_w else 0.0
        avg_comp = float(np.mean(self.vdd_comp_w)) if self.vdd_comp_w else 0.0
        avg_soc = float(np.mean(self.vdd_soc_w)) if self.vdd_soc_w else 0.0
        avg_gpu = float(np.mean(self.gpu_loads)) if self.gpu_loads else 0.0
        avg_gpu_mhz = float(np.mean(self.gpu_freqs)) if self.gpu_freqs else 0.0
        avg_cpu = float(np.mean(self.cpu_loads)) if self.cpu_loads else 0.0
        avg_emc = float(np.mean(self.emc_loads)) if self.emc_loads else 0.0
        peak_ram = float(np.max(self.ram_used_mb)) if self.ram_used_mb else 0.0
        peak_tj = float(np.max(self.tj_temps_c)) if self.tj_temps_c else 0.0
        peak_gpu_temp = float(np.max(self.gpu_temps_c)) if self.gpu_temps_c else peak_tj

        return {
            "avg_infer_power_w": avg_vdd_in,
            "peak_infer_power_w": peak_vdd_in,
            "compute_rail_power_w": avg_comp,
            "soc_rail_power_w": avg_soc,
            "avg_gpu_load_pct": avg_gpu,
            "avg_gpu_freq_mhz": avg_gpu_mhz,
            "avg_cpu_load_pct": avg_cpu,
            "avg_emc_load_pct": avg_emc,
            "peak_ram_mb": peak_ram,
            "peak_gpu_temp_c": peak_gpu_temp,
            "peak_tj_temp_c": peak_tj,
        }


def _trt_dtype_to_torch(dtype):
    mapping = {
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int8: torch.int8,
        trt.bool: torch.bool,
    }
    uint8_dt = getattr(trt, "uint8", None)
    if uint8_dt is not None:
        mapping[uint8_dt] = torch.uint8
    if dtype not in mapping:
        raise TypeError(f"Unsupported TensorRT tensor dtype: {dtype}")
    return mapping[dtype]


def _read_trt_engine_bytes(engine_file: Path) -> bytes:
    """Strip Ultralytics' 4-byte length + JSON metadata header if present."""
    raw = engine_file.read_bytes()
    if len(raw) > 4:
        meta_len = int.from_bytes(raw[:4], byteorder="little")
        if 0 < meta_len < len(raw) - 4 and raw[4:5] == b"{":
            return raw[4 + meta_len:]
    return raw


def _build_fp16_engine_with_builder_opt5(
    base_model: YOLO,
    pt_file: Path,
    engine_file: Path,
    imgsz: tuple,
    batch_size: int,
    workspace_gib: int,
    fp16_io: bool = False,
):
    """
    Export static ONNX and compile a TensorRT FP16 engine with builder_optimization_level=5
    and a persistent ITimingCache, wrapped with Ultralytics' metadata header so YOLO.val()
    and YOLO.predict() load the same engine file cleanly.
    """
    onnx_path = Path(
        base_model.export(
            format="onnx",
            imgsz=imgsz,
            batch=batch_size,
            dynamic=False,
            simplify=True,
            half=False,
            device=0,
        )
    )

    try:
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network_flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        network = builder.create_network(network_flags)
        parser = trt.OnnxParser(network, logger)

        if not parser.parse_from_file(str(onnx_path)):
            errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f"ONNX parse failed for {onnx_path.name}:\n{errs}")

        if fp16_io:
            for i in range(network.num_inputs):
                inp = network.get_input(i)
                if inp.dtype == trt.DataType.FLOAT:
                    inp.dtype = trt.DataType.HALF
            for i in range(network.num_outputs):
                out = network.get_output(i)
                if out.dtype == trt.DataType.FLOAT:
                    out.dtype = trt.DataType.HALF

        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gib) << 30)
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if hasattr(config, "builder_optimization_level"):
            config.builder_optimization_level = 5

        timing_cache = None
        if hasattr(config, "create_timing_cache"):
            cache_bytes = TIMING_CACHE_FILE.read_bytes() if TIMING_CACHE_FILE.exists() else b""
            timing_cache = config.create_timing_cache(cache_bytes)
            config.set_timing_cache(timing_cache, ignore_mismatch=False)

        serialized = builder.build_serialized_network(network, config)
        if serialized is None:
            raise RuntimeError(f"TensorRT Builder returned None for {pt_file.name}")

        if timing_cache is not None:
            TIMING_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            TIMING_CACHE_FILE.write_bytes(bytes(timing_cache.serialize()))

        stride_val = 32
        try:
            stride_val = int(max(int(base_model.stride.max()), 32))
        except Exception:
            pass
        names_dict = {int(k): str(v) for k, v in (base_model.names or {}).items()}
        meta = {
            "batch": int(batch_size),
            "imgsz": [int(imgsz[0]), int(imgsz[1])],
            "stride": stride_val,
            "task": "detect",
            "names": names_dict,
            "channels": 3,
        }
        meta_bytes = json.dumps(meta).encode("utf-8")

        engine_file.parent.mkdir(parents=True, exist_ok=True)
        with open(engine_file, "wb") as f:
            f.write(struct.pack("<I", len(meta_bytes)))
            f.write(meta_bytes)
            f.write(bytes(serialized))
    finally:
        if onnx_path.exists():
            onnx_path.unlink()


def build_tensorrt_engine(
    pt_file: Path,
    engine_file: Path,
    precision: str,
    imgsz: tuple,
    batch_size: int,
    data_yaml: str,
    calib_split: str,
    workspace_gib: int = TRT_WORKSPACE_GIB,
    builder_opt5: bool = False,
    fp16_io: bool = False,
):
    """Build or reuse a static-batch TensorRT FP16 or calibrated INT8 engine."""
    if engine_file.exists():
        print(f"  [Cache Hit] Reusing existing engine: {engine_file}")
        return 0.0

    print(
        f"  [TRT Build] Exporting {pt_file.name} -> {engine_file.name} "
        f"({precision}, batch={batch_size}, {imgsz[1]}x{imgsz[0]}, workspace={workspace_gib} GiB)..."
    )
    base_model = YOLO(str(pt_file))
    t0 = time.perf_counter()

    try:
        if precision == "FP16" and builder_opt5:
            try:
                print(
                    f"  [TRT Build] Compiling FP16 via ONNX + TRT Builder "
                    f"(opt_level=5, timing_cache, fp16_io={fp16_io})..."
                )
                _build_fp16_engine_with_builder_opt5(
                    base_model,
                    pt_file,
                    engine_file,
                    imgsz,
                    batch_size=batch_size,
                    workspace_gib=workspace_gib,
                    fp16_io=fp16_io,
                )
                if batch_size == 1:
                    _check = YOLO(str(engine_file), task="detect")
                    del _check
                build_min = (time.perf_counter() - t0) / 60.0
                print(f"  [TRT Build] Ready (opt5) in {build_min:.2f} min -> {engine_file}")
                return build_min
            except Exception as exc:
                print(f"  [TRT Build] opt5 path fell back to Ultralytics export ({exc}).")
                if engine_file.exists():
                    engine_file.unlink()

        export_kwargs = {
            "format": "engine",
            "imgsz": imgsz,
            "batch": batch_size,
            "dynamic": False,
            "simplify": True,
            "workspace": workspace_gib,
            "device": 0,
        }

        supports_quantize_arg = hasattr(DEFAULT_CFG, "quantize")
        if precision == "FP16":
            if supports_quantize_arg:
                export_kwargs["quantize"] = 16
            else:
                export_kwargs["half"] = True
        elif precision == "INT8":
            if supports_quantize_arg:
                export_kwargs.update(
                    {"quantize": 8, "data": data_yaml, "split": calib_split, "fraction": 1.0}
                )
            else:
                export_kwargs.update(
                    {"int8": True, "half": True, "data": data_yaml, "split": calib_split}
                )
        else:
            raise ValueError(f"Unsupported precision: {precision}")

        exported_path = Path(base_model.export(**export_kwargs))
        build_min = (time.perf_counter() - t0) / 60.0

        engine_file.parent.mkdir(parents=True, exist_ok=True)
        if exported_path.resolve() != engine_file.resolve():
            shutil.move(str(exported_path), str(engine_file))

        print(f"  [TRT Build] Ready in {build_min:.2f} min -> {engine_file}")
        return build_min
    finally:
        del base_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class NativeTRTRunner:
    """
    Zero-Ultralytics-overhead TensorRT runner with TWO CUDA Graphs (no pycuda needed on JetPack 6.2):
      1) `e2e_graph`: captures GPU BGR->RGB + Normalize + Bilinear LetterBox + TRT execute_async_v3
      2) `raw_graph`: captures pure GPU-resident TRT execute_async_v3
    """

    def __init__(self, engine_file: Path, src_hw: tuple, dst_hw: tuple):
        self.engine_file = Path(engine_file)
        self.src_h, self.src_w = int(src_hw[0]), int(src_hw[1])
        self.dst_h, self.dst_w = int(dst_hw[0]), int(dst_hw[1])

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(_read_trt_engine_bytes(self.engine_file))
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_file}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError(f"Failed to create execution context: {self.engine_file}")

        self.stream = torch.cuda.Stream(device=0)
        self._use_v3 = hasattr(self.context, "execute_async_v3")

        self.input_names = []
        self.output_names = []
        self.gpu_buffers = {}
        self.host_outputs = {}
        self._bindings_v2 = []

        if self._use_v3 and hasattr(self.engine, "num_io_tensors"):
            for i in range(self.engine.num_io_tensors):
                name = self.engine.get_tensor_name(i)
                shape = tuple(int(d) for d in self.engine.get_tensor_shape(name))
                dtype = _trt_dtype_to_torch(self.engine.get_tensor_dtype(name))
                mode = self.engine.get_tensor_mode(name)

                buf = torch.empty(shape, dtype=dtype, device="cuda")
                self.gpu_buffers[name] = buf
                self.context.set_tensor_address(name, int(buf.data_ptr()))

                if mode == trt.TensorIOMode.INPUT:
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
                    self.host_outputs[name] = torch.empty(shape, dtype=dtype, pin_memory=True)
        else:
            self._use_v3 = False
            for i in range(self.engine.num_bindings):
                name = self.engine.get_binding_name(i)
                shape = tuple(int(d) for d in self.engine.get_binding_shape(i))
                dtype = _trt_dtype_to_torch(self.engine.get_binding_dtype(i))
                buf = torch.empty(shape, dtype=dtype, device="cuda")
                self.gpu_buffers[name] = buf
                self._bindings_v2.append(int(buf.data_ptr()))
                if self.engine.binding_is_input(i):
                    self.input_names.append(name)
                else:
                    self.output_names.append(name)
                    self.host_outputs[name] = torch.empty(shape, dtype=dtype, pin_memory=True)

        if len(self.input_names) != 1:
            raise RuntimeError(f"Expected 1 input tensor, got {self.input_names}")
        self.input_name = self.input_names[0]
        self.gpu_input = self.gpu_buffers[self.input_name]
        self.input_dtype = self.gpu_input.dtype
        self.batch_size = int(self.gpu_input.shape[0])

        # Pre-fill letterbox border with Ultralytics gray (114 / 255.0)
        self.gpu_input.fill_(114.0 / 255.0)

        # Compute static LetterBox geometry for (src_h, src_w) -> (dst_h, dst_w)
        r = min(self.dst_h / self.src_h, self.dst_w / self.src_w)
        self.new_w = int(round(self.src_w * r))
        self.new_h = int(round(self.src_h * r))
        dw = (self.dst_w - self.new_w) / 2.0
        dh = (self.dst_h - self.new_h) / 2.0
        self.pad_top = int(round(dh - 0.1))
        self.pad_left = int(round(dw - 0.1))

        # Small (~3.8 MB) pinned staging buffer for H2D BGR uint8 frames
        self.host_bgr_pinned = torch.empty(
            (self.src_h, self.src_w, 3), dtype=torch.uint8, pin_memory=True
        )
        self.host_bgr_np = self.host_bgr_pinned.numpy()
        self.gpu_bgr_u8 = torch.empty(
            (self.src_h, self.src_w, 3), dtype=torch.uint8, device="cuda"
        )

        # Warmup once on stream before CUDA Graph capture so TRT initializes internal handles
        self._enqueue_once()
        self.stream.synchronize()

        self.raw_graph = None
        self.e2e_graph = None
        self.cuda_graph_active = False
        self.e2e_graph_active = False
        self._capture_cuda_graphs()

    def _enqueue_once(self):
        if self._use_v3:
            ok = self.context.execute_async_v3(int(self.stream.cuda_stream))
        else:
            ok = self.context.execute_async_v2(self._bindings_v2, int(self.stream.cuda_stream))
        if not ok:
            raise RuntimeError("TensorRT enqueue failed.")

    def _gpu_preprocess_ops(self):
        """Pure GPU-to-GPU BGR2RGB + normalize + bilinear resize + letterbox placement."""
        rgb = self.gpu_bgr_u8.permute(2, 0, 1).flip(0).unsqueeze(0).to(dtype=self.input_dtype)
        rgb.mul_(1.0 / 255.0)
        if self.new_h != self.src_h or self.new_w != self.src_w:
            rgb = F.interpolate(
                rgb, size=(self.new_h, self.new_w), mode="bilinear", align_corners=False
            )
        self.gpu_input[
            :1,
            :,
            self.pad_top : self.pad_top + self.new_h,
            self.pad_left : self.pad_left + self.new_w,
        ].copy_(rgb)

    def _capture_cuda_graphs(self):
        # 1. Pure Raw TRT CUDA Graph
        try:
            with torch.cuda.stream(self.stream):
                for _ in range(3):
                    self._enqueue_once()
            self.stream.synchronize()

            g_raw = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g_raw, stream=self.stream):
                self._enqueue_once()
            self.stream.synchronize()

            self.raw_graph = g_raw
            self.cuda_graph_active = True
        except Exception as exc:
            self.raw_graph = None
            self.cuda_graph_active = False
            print(f"  [Native TRT] Raw CUDA Graph unavailable ({exc}); using execute_async_v3.")

        # 2. Unified GPU-Preprocess + TRT CUDA Graph (for batch=1 Opt_E2E)
        if self.batch_size == 1:
            try:
                with torch.cuda.stream(self.stream):
                    for _ in range(3):
                        self._gpu_preprocess_ops()
                        self._enqueue_once()
                self.stream.synchronize()

                g_e2e = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g_e2e, stream=self.stream):
                    self._gpu_preprocess_ops()
                    self._enqueue_once()
                self.stream.synchronize()

                self.e2e_graph = g_e2e
                self.e2e_graph_active = True
            except Exception as exc:
                self.e2e_graph = None
                self.e2e_graph_active = False
                print(f"  [Native TRT] Unified E2E CUDA Graph unavailable ({exc}).")

        print(
            f"  [Native TRT] Graphs ready | RawGraph={self.cuda_graph_active} | "
            f"UnifiedE2EGraph={self.e2e_graph_active}"
        )

    def _stage_frame_to_pinned(self, frame_bgr: np.ndarray):
        if frame_bgr.shape[0] != self.src_h or frame_bgr.shape[1] != self.src_w:
            frame_bgr = cv2.resize(
                frame_bgr, (self.src_w, self.src_h), interpolation=cv2.INTER_LINEAR
            )
        np.copyto(self.host_bgr_np, frame_bgr)

    def preprocess_on_stream(self, frame_bgr: np.ndarray):
        """Copy BGR uint8 frame -> pinned -> async H2D -> GPU BGR2RGB + LetterBox + normalize."""
        self._stage_frame_to_pinned(frame_bgr)
        with torch.cuda.stream(self.stream):
            self.gpu_bgr_u8.copy_(self.host_bgr_pinned, non_blocking=True)
            self._gpu_preprocess_ops()

    def run_opt_e2e(self, frame_bgr: np.ndarray):
        """Pinned H2D -> Unified GPU-Preprocess + TRT CUDA Graph -> Pinned D2H."""
        self._stage_frame_to_pinned(frame_bgr)
        with torch.cuda.stream(self.stream):
            self.gpu_bgr_u8.copy_(self.host_bgr_pinned, non_blocking=True)
            if self.e2e_graph_active:
                self.e2e_graph.replay()
            else:
                self._gpu_preprocess_ops()
                if self.cuda_graph_active:
                    self.raw_graph.replay()
                else:
                    self._enqueue_once()
            for name in self.output_names:
                self.host_outputs[name].copy_(self.gpu_buffers[name], non_blocking=True)
        self.stream.synchronize()

    def run_raw_trt(self):
        """Pure GPU-resident TensorRT kernel pass via CUDA Graph replay."""
        with torch.cuda.stream(self.stream):
            if self.cuda_graph_active:
                self.raw_graph.replay()
            else:
                self._enqueue_once()
        self.stream.synchronize()

    def close(self):
        self.raw_graph = None
        self.e2e_graph = None
        self.gpu_buffers.clear()
        self.host_outputs.clear()
        self.gpu_input = None
        self.gpu_bgr_u8 = None
        self.host_bgr_pinned = None
        self.host_bgr_np = None
        self.context = None
        self.engine = None
        self.runtime = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def preload_ram_frames(img_dir, limit):
    """Pre-load BGR frames into 8 GB LPDDR5 RAM to remove storage I/O from latency timing."""
    paths = sorted(
        p for p in glob.glob(os.path.join(str(img_dir), "*"))
        if os.path.splitext(p)[1].lower() in (".jpg", ".jpeg", ".png")
    )[:limit]
    frames = [cv2.imread(p) for p in paths]
    frames = [f for f in frames if f is not None]
    if not frames:
        raise FileNotFoundError(f"No test images found in {img_dir}")
    print(f"[RAM Pre-Load] Cached {len(frames)} decoded frames in LPDDR5 RAM.")
    return frames


def load_completed(csv_path):
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                model = row.get("Model", "").strip()
                prec = row.get("Numerical_Precision", "").strip()
                res = row.get("Resolution", "").strip()
                if model and prec and res:
                    done.add((model, prec, res))
    return done


def append_csv(csv_path, row):
    exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def run_timed_pass(fn, n_frames, monitor, min_duration_sec=0.0, items_per_iter=1):
    """Run at least `n_frames` iterations (and `min_duration_sec` for steady tegrastats power)."""
    latencies_ms = []
    monitor.start()
    t0 = time.perf_counter()
    i = 0
    while i < n_frames or (time.perf_counter() - t0) < min_duration_sec:
        t_frame = time.perf_counter()
        fn(i)
        latencies_ms.append(((time.perf_counter() - t_frame) * 1000.0) / items_per_iter)
        i += 1
    total_s = time.perf_counter() - t0
    stats = monitor.stop()
    total_frames = i * items_per_iter
    fps = total_frames / total_s if total_s > 0 else 0.0
    joules = stats["avg_infer_power_w"] / fps if fps > 0 else 0.0
    return {
        "mean_ms": float(np.mean(latencies_ms)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
        "fps": fps,
        "joules_per_frame": joules,
        "stats": stats,
        "iters": i,
    }


def main():
    parser = argparse.ArgumentParser(description="Jetson Orin Nano Super FP16 + INT8 TensorRT Benchmark")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="Model names to benchmark")
    parser.add_argument(
        "--precisions",
        nargs="+",
        default=DEFAULT_PRECISIONS,
        choices=["FP16", "INT8"],
        help="Precisions to build and benchmark",
    )
    parser.add_argument(
        "--imgsz",
        nargs=2,
        type=int,
        default=list(INFER_IMGSZ),
        metavar=("H", "W"),
        help="Inference resolution (H W), e.g., 960 1280 or 640 640",
    )
    parser.add_argument("--eval-split", default=EVAL_SPLIT, help="Dataset split for mAP evaluation")
    parser.add_argument("--calib-split", default=CALIB_SPLIT, help="Dataset split for INT8 PTQ calibration")
    parser.add_argument("--workspace", type=int, default=TRT_WORKSPACE_GIB, help="TRT builder workspace in GiB")
    parser.add_argument(
        "--builder-opt5",
        action="store_true",
        help="Compile FP16 via ONNX + TensorRT Builder (optimization_level=5 + timing cache)",
    )
    parser.add_argument(
        "--fp16-io",
        action="store_true",
        help="Force FP16 tensor I/O bindings when compiling FP16 engines (auto-enables --builder-opt5)",
    )
    parser.add_argument(
        "--throughput-batch",
        type=int,
        default=0,
        help="Optional static batch size > 1 (e.g., 4) for batched Raw TRT throughput pass",
    )
    parser.add_argument("--jetson-clocks", action="store_true", help="Lock clocks via jetson_clocks (requires root)")
    args = parser.parse_args()

    imgsz = (int(args.imgsz[0]), int(args.imgsz[1]))
    res_str = f"{imgsz[1]}x{imgsz[0]}"
    use_opt5 = args.builder_opt5 or args.fp16_io

    ENGINE_DIR.mkdir(parents=True, exist_ok=True)
    nvp_mode = configure_orin_runtime(lock_clocks=args.jetson_clocks)
    if os.geteuid() != 0:
        print(
            "[Note] Running without root; tegrastats may omit EMC_FREQ and GPU clock MHz. "
            "Use 'sudo -E' for full stats."
        )

    frames = preload_ram_frames(TEST_IMG_DIR, MAX_RAM_IMAGES)
    src_hw = frames[0].shape[:2]
    completed = load_completed(OUTPUT_CSV)
    monitor = TegrastatsMonitor(interval_ms=100)

    for model_name in args.models:
        is_yolo26 = "yolo26" in model_name
        pt_file = EXPORT_DIR / f"{model_name}_best.pt"
        if not pt_file.exists():
            print(f"[SKIP] Missing checkpoint: {pt_file}")
            continue

        for prec in args.precisions:
            num_prec_label = f"TensorRT {prec}"
            if (model_name, num_prec_label, res_str) in completed:
                print(f"[SKIP] {model_name} | {num_prec_label} | {res_str} already recorded.")
                continue

            engine_file = ENGINE_DIR / f"{model_name}_{prec.lower()}_{res_str}.engine"
            print(
                f"\n{'='*72}\nJetson Orin Nano Super | {model_name} | {num_prec_label} | "
                f"{res_str} (NMS-Free={is_yolo26})\n{'='*72}"
            )

            runner = None
            batch_runner = None
            try:
                build_min = build_tensorrt_engine(
                    pt_file,
                    engine_file,
                    prec,
                    imgsz,
                    batch_size=1,
                    data_yaml=DATA_YAML,
                    calib_split=args.calib_split,
                    workspace_gib=args.workspace,
                    builder_opt5=use_opt5,
                    fp16_io=args.fp16_io,
                )
                engine_mb = engine_file.stat().st_size / (1024.0 * 1024.0)
                trt_model = YOLO(str(engine_file), task="detect")

                # 1. Held-out accuracy evaluation
                val_metrics = trt_model.val(
                    data=DATA_YAML,
                    imgsz=imgsz,
                    batch=1,
                    split=args.eval_split,
                    device=0,
                    verbose=False,
                )
                map50 = float(val_metrics.box.map50)
                map50_95 = float(val_metrics.box.map)
                box_precision = float(val_metrics.box.mp)
                recall = float(val_metrics.box.mr)

                # 2. Pass 1: Ultralytics predict() warmup & timed loop (desktop-parity E2E baseline)
                for i in range(WARMUP_FRAMES):
                    trt_model.predict(
                        frames[i % len(frames)],
                        imgsz=imgsz,
                        device=0,
                        nms=not is_yolo26,
                        verbose=False,
                    )
                torch.cuda.synchronize()

                def _pred_orin(idx):
                    trt_model.predict(
                        frames[idx % len(frames)],
                        imgsz=imgsz,
                        device=0,
                        nms=not is_yolo26,
                        verbose=False,
                    )
                    torch.cuda.synchronize()

                pred_res = run_timed_pass(
                    _pred_orin,
                    BENCHMARK_FRAMES,
                    monitor,
                    min_duration_sec=0.0,
                )

                # Free Ultralytics TRT context before loading native TRT runner in 8 GB LPDDR5
                del trt_model
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # 3. Native TensorRT + Dual CUDA Graph runner
                runner = NativeTRTRunner(engine_file, src_hw=src_hw, dst_hw=imgsz)

                # Pass 2: Unified GPU-preprocessed End-to-End CUDA Graph pass
                for i in range(WARMUP_FRAMES):
                    runner.run_opt_e2e(frames[i % len(frames)])

                opt_res = run_timed_pass(
                    lambda idx: runner.run_opt_e2e(frames[idx % len(frames)]),
                    BENCHMARK_FRAMES,
                    monitor,
                    min_duration_sec=MIN_RAW_TELEMETRY_SEC,
                )

                # Pass 3: Pure GPU-resident Raw TRT + CUDA Graph ceiling
                runner.preprocess_on_stream(frames[0])
                runner.stream.synchronize()
                for _ in range(WARMUP_FRAMES):
                    runner.run_raw_trt()

                raw_res = run_timed_pass(
                    lambda _idx: runner.run_raw_trt(),
                    BENCHMARK_FRAMES,
                    monitor,
                    min_duration_sec=MIN_RAW_TELEMETRY_SEC,
                )

                cuda_graph_active = runner.cuda_graph_active
                e2e_graph_active = runner.e2e_graph_active
                runner.close()
                runner = None

                # 4. Optional static batch > 1 Raw TRT throughput pass
                batch_res = None
                if args.throughput_batch > 1:
                    b_engine = ENGINE_DIR / (
                        f"{model_name}_{prec.lower()}_b{args.throughput_batch}_{res_str}.engine"
                    )
                    build_tensorrt_engine(
                        pt_file,
                        b_engine,
                        prec,
                        imgsz,
                        batch_size=args.throughput_batch,
                        data_yaml=DATA_YAML,
                        calib_split=args.calib_split,
                        workspace_gib=args.workspace,
                        builder_opt5=use_opt5,
                        fp16_io=args.fp16_io,
                    )
                    batch_runner = NativeTRTRunner(b_engine, src_hw=src_hw, dst_hw=imgsz)
                    batch_runner.preprocess_on_stream(frames[0])
                    batch_runner.stream.synchronize()
                    for _ in range(WARMUP_FRAMES):
                        batch_runner.run_raw_trt()

                    batch_res = run_timed_pass(
                        lambda _idx: batch_runner.run_raw_trt(),
                        max(100, BENCHMARK_FRAMES // args.throughput_batch),
                        monitor,
                        min_duration_sec=MIN_RAW_TELEMETRY_SEC,
                        items_per_iter=args.throughput_batch,
                    )
                    batch_runner.close()
                    batch_runner = None

                p_stats = pred_res["stats"]
                o_stats = opt_res["stats"]
                r_stats = raw_res["stats"]
                b_stats = batch_res["stats"] if batch_res else {}

                row = {
                    # --- Original 27 desktop-parity columns ---
                    "Platform": f"Jetson Orin Nano Super 8GB ({nvp_mode})",
                    "Model": model_name,
                    "Numerical_Precision": num_prec_label,
                    "Resolution": res_str,
                    "NMS_Free": is_yolo26,
                    "Engine_Size_MB": round(engine_mb, 2),
                    "TRT_Build_Min": round(build_min, 2),
                    "mAP50": round(map50, 4),
                    "mAP50_95": round(map50_95, 4),
                    "Box_Precision": round(box_precision, 4),
                    "Recall": round(recall, 4),
                    "Latency_ms": round(pred_res["mean_ms"], 2),
                    "P95_Latency_ms": round(pred_res["p95_ms"], 2),
                    "P99_Latency_ms": round(pred_res["p99_ms"], 2),
                    "FPS": round(pred_res["fps"], 2),
                    "Avg_Infer_Power_W": round(p_stats["avg_infer_power_w"], 2),
                    "Peak_Infer_Power_W": round(p_stats["peak_infer_power_w"], 2),
                    "Compute_Rail_Power_W": round(p_stats["compute_rail_power_w"], 2),
                    "SOC_Rail_Power_W": round(p_stats["soc_rail_power_w"], 2),
                    "Energy_Joules_per_Frame": round(pred_res["joules_per_frame"], 4),
                    "Avg_GPU_Load_Pct": round(p_stats["avg_gpu_load_pct"], 1),
                    "Avg_GPU_Freq_MHz": round(p_stats["avg_gpu_freq_mhz"], 1),
                    "Avg_CPU_Load_Pct": round(p_stats["avg_cpu_load_pct"], 1),
                    "Avg_EMC_Load_Pct": round(p_stats["avg_emc_load_pct"], 1),
                    "Peak_RAM_MB": round(p_stats["peak_ram_mb"], 1),
                    "Peak_GPU_Temp_C": round(p_stats["peak_gpu_temp_c"], 1),
                    "Peak_Tj_Temp_C": round(p_stats["peak_tj_temp_c"], 1),
                    # --- Unified GPU-preprocessed + CUDA Graph TRT end-to-end columns ---
                    "Opt_E2E_Latency_ms": round(opt_res["mean_ms"], 2),
                    "Opt_E2E_P95_Latency_ms": round(opt_res["p95_ms"], 2),
                    "Opt_E2E_P99_Latency_ms": round(opt_res["p99_ms"], 2),
                    "Opt_E2E_FPS": round(opt_res["fps"], 2),
                    "Opt_E2E_Avg_Power_W": round(o_stats["avg_infer_power_w"], 2),
                    "Opt_E2E_Energy_J_per_Frame": round(opt_res["joules_per_frame"], 4),
                    "Opt_E2E_GPU_Load_Pct": round(o_stats["avg_gpu_load_pct"], 1),
                    "Opt_E2E_CPU_Load_Pct": round(o_stats["avg_cpu_load_pct"], 1),
                    # --- Pure Raw TRT + CUDA Graph ceiling columns ---
                    "Raw_TRT_Latency_ms": round(raw_res["mean_ms"], 2),
                    "Raw_TRT_P95_Latency_ms": round(raw_res["p95_ms"], 2),
                    "Raw_TRT_P99_Latency_ms": round(raw_res["p99_ms"], 2),
                    "Raw_TRT_FPS": round(raw_res["fps"], 2),
                    "Raw_TRT_Avg_Power_W": round(r_stats["avg_infer_power_w"], 2),
                    "Raw_TRT_Peak_Power_W": round(r_stats["peak_infer_power_w"], 2),
                    "Raw_TRT_Energy_J_per_Frame": round(raw_res["joules_per_frame"], 4),
                    "Raw_TRT_GPU_Load_Pct": round(r_stats["avg_gpu_load_pct"], 1),
                    "Raw_TRT_GPU_Freq_MHz": round(r_stats["avg_gpu_freq_mhz"], 1),
                    "Raw_TRT_CPU_Load_Pct": round(r_stats["avg_cpu_load_pct"], 1),
                    "Raw_TRT_EMC_Load_Pct": round(r_stats["avg_emc_load_pct"], 1),
                    "Raw_TRT_Peak_RAM_MB": round(r_stats["peak_ram_mb"], 1),
                    "Raw_TRT_Peak_GPU_Temp_C": round(r_stats["peak_gpu_temp_c"], 1),
                    "Raw_TRT_Peak_Tj_Temp_C": round(r_stats["peak_tj_temp_c"], 1),
                    "CUDA_Graph_Active": cuda_graph_active,
                    "Unified_E2E_Graph_Active": e2e_graph_active,
                    # --- Optional static batched Raw TRT throughput columns ---
                    "Throughput_Batch_Size": args.throughput_batch if batch_res else "",
                    "Batch_Raw_TRT_Latency_ms_per_Img": round(batch_res["mean_ms"], 2) if batch_res else "",
                    "Batch_Raw_TRT_FPS": round(batch_res["fps"], 2) if batch_res else "",
                    "Batch_Raw_TRT_Avg_Power_W": round(b_stats["avg_infer_power_w"], 2) if batch_res else "",
                    "Batch_Raw_TRT_Energy_J_per_Frame": round(batch_res["joules_per_frame"], 4) if batch_res else "",
                }
                append_csv(OUTPUT_CSV, row)
                completed.add((model_name, num_prec_label, res_str))
                print(
                    f"  [DONE] {model_name} ({prec}) -> mAP50={row['mAP50']} | "
                    f"Predict={row['FPS']} FPS ({row['Latency_ms']} ms) | "
                    f"OptE2E={row['Opt_E2E_FPS']} FPS ({row['Opt_E2E_Latency_ms']} ms) | "
                    f"RawTRT={row['Raw_TRT_FPS']} FPS ({row['Raw_TRT_Latency_ms']} ms, Graph={cuda_graph_active})"
                )

                time.sleep(COOLDOWN_SEC)

            except Exception as exc:
                monitor.stop()
                if runner is not None:
                    runner.close()
                if batch_runner is not None:
                    batch_runner.close()
                print(f"  [ERROR] {model_name} ({prec}) failed: {exc}")
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

    print(f"\nFinished! Saved Jetson Orin Nano Super benchmark results to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
