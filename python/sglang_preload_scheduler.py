"""Experimental single-GPU launcher: import the scheduler before args are ready.

Run with the checkout's python directory on PYTHONPATH:
  SGLANG_NUMA_BIND_V2=0 python -m sglang_preload_scheduler <server args>

This module intentionally lives outside the sglang package and imports only
stdlib at module scope. It preserves the native scheduler entry point and
ready protocol; only the time of process creation/config delivery changes.
"""

import json
import multiprocessing as mp
import os
import sys
import time
import traceback


def _mark(event, start, **fields):
    print(
        "PRELOAD_STARTUP "
        + json.dumps(
            dict(
                event=event,
                pid=os.getpid(),
                elapsed_s=time.monotonic() - start,
                **fields,
            )
        ),
        flush=True,
    )


def _install_observer():
    if os.environ.get("OFFLINE_DEPLOY_STEP1_OBSERVE") == "1":
        from runtime_observer import install

        install()


def _import_environment():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 1 or not visible[0] or visible[0] == "-1":
        raise ValueError(
            "Preload experiment requires exactly one CUDA_VISIBLE_DEVICES entry"
        )
    if os.environ.get("SGLANG_NUMA_BIND_V2") != "0":
        raise ValueError("Set SGLANG_NUMA_BIND_V2=0 in both comparison arms")
    # Match _set_envs_and_config for the supported single-rank, non-symm-mem
    # configuration before imports can initialize CUDA or cache env values.
    return dict(
        CUDA_VISIBLE_DEVICES=visible[0],
        CUDA_DEVICE_MAX_CONNECTIONS="8",
        CUDA_MODULE_LOADING="AUTO",
        NCCL_CUMEM_ENABLE=os.environ.get("NCCL_CUMEM_ENABLE", "0"),
        NCCL_NVLS_ENABLE=os.environ.get("NCCL_NVLS_ENABLE", "0"),
        TRTLLM_ENABLE_PDL=os.environ.get("TRTLLM_ENABLE_PDL", "1"),
        CUTE_DSL_LOG_LEVEL=os.environ.get("CUTE_DSL_LOG_LEVEL", "30"),
        CUTE_DSL_LOG_TO_CONSOLE=os.environ.get("CUTE_DSL_LOG_TO_CONSOLE", "1"),
    )


def _scheduler_entry(config_reader, ready_writer, environment, start):
    os.environ.update(environment)
    _mark("child_import_begin", start)
    try:
        _install_observer()
        from sglang.srt.managers.scheduler import run_scheduler_process
        from sglang.srt.utils import set_ulimit

        _mark("child_import_end", start)
        # EOF also releases a preloaded worker if the parent fails before send.
        try:
            server_args, port_args, run_id = config_reader.recv()
        except EOFError:
            return
        os.environ["SGLANG_RUN_ID"] = run_id
        set_ulimit()
        _mark("child_config_received", start)
        run_scheduler_process(
            server_args, port_args, 0, 0, 0, 0, 0, 0, None, ready_writer
        )
    except BaseException:
        traceback.print_exc()
        try:
            ready_writer.send({"status": "error"})
        except (BrokenPipeError, OSError):
            pass
        raise
    finally:
        config_reader.close()
        ready_writer.close()


def _validate(args):
    sizes = ("tp_size", "pp_size", "dp_size", "dcp_size", "attn_cp_size", "nnodes")
    if (
        args.device != "cuda"
        or any(getattr(args, name) != 1 for name in sizes)
        or args.base_gpu_id != 0
        or args.node_rank != 0
        or args.enable_memory_saver
        or args.enable_metrics
        or args.enable_symm_mem
        or args.enable_nccl_nvls
        or args.ep_join_mode is not None
        or args.use_ray
        or args.encoder_only
        or args.grpc_mode
        or args.smg_grpc_mode
        or args.tokenizer_worker_num != 1
        or args.weight_cache_mode != "off"
    ):
        raise ValueError(
            "Scheduler preload experiment supports the single-GPU HTTP configuration only"
        )


def main():
    sys.dont_write_bytecode = True
    start = time.monotonic()
    environment = _import_environment()
    ctx = mp.get_context("spawn")
    config_reader, config_writer = ctx.Pipe(duplex=False)
    ready_reader, ready_writer = ctx.Pipe(duplex=False)
    worker = ctx.Process(
        target=_scheduler_entry,
        args=(config_reader, ready_writer, environment, start),
        name="preloaded-scheduler",
    )
    worker.start()
    config_reader.close()
    ready_writer.close()
    _mark("child_created", start, child_pid=worker.pid)
    engine = original_launch = None
    try:
        _mark("parent_import_begin", start)
        _install_observer()
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args

        load_plugins()
        args = prepare_server_args(sys.argv[1:])
        _validate(args)
        _mark("parent_args_ready", start)
        # Preserve the normal HTTP import order before replacing the spawn site.
        from sglang.srt.entrypoints import http_server  # noqa: F401
        from sglang.srt.entrypoints import engine

        _mark("parent_import_end", start)
        original_launch = vars(engine.Engine)["_launch_scheduler_processes"]
        used = False

        def adopt(cls, server_args, port_args, run_scheduler_process_func):
            nonlocal used
            _validate(server_args)
            if used:
                raise RuntimeError("The preloaded scheduler can be adopted only once")
            for key, expected in environment.items():
                if os.environ.get(key) != expected:
                    raise ValueError(f"Import-time environment changed for {key}")
            if run_scheduler_process_func is not engine.run_scheduler_process:
                raise ValueError("Custom scheduler entry points are not supported")
            used = True
            infos = []

            def wait_for_ready():
                # Engine calls this after init_tokenizer_manager. Its MM IPC
                # pool must exist before the worker measures free GPU memory;
                # sending earlier changes KV/Mamba capacities and graph sizes.
                if infos:
                    return
                _mark("parent_config_send", start, child_pid=worker.pid)
                config_writer.send(
                    (server_args, port_args, os.environ["SGLANG_RUN_ID"])
                )
                config_writer.close()
                infos.extend(engine._wait_for_scheduler_ready([ready_reader], [worker]))
                _mark("child_ready", start, child_pid=worker.pid)

            return (
                engine.SchedulerInitResult(
                    scheduler_infos=infos,
                    all_child_pids=[worker.pid],
                    wait_for_ready=wait_for_ready,
                    block_until_scheduler_exits=worker.join,
                ),
                [worker],
            )

        engine.Engine._launch_scheduler_processes = classmethod(adopt)
        run_server(args)
    finally:
        config_writer.close()
        ready_reader.close()
        if original_launch is not None:
            engine.Engine._launch_scheduler_processes = original_launch
        if worker.is_alive():
            worker.terminate()
        worker.join(timeout=5)
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)
        if engine is not None:
            engine.kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
