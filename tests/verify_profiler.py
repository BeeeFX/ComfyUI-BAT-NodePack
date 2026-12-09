"""
Verify the BAT Profiler.

Run:  ./env/bin/python ComfyUI/custom_nodes/ComfyUI-BAT-NodePack/tests/verify_profiler.py

Covers the three things that are easy to get quietly wrong:

* the **arming gate** — an unarmed client must take the original code
  path, byte for byte, or we have slowed down everyone on the box;
* the **payload walker** — it must count real tensor bytes, stay inside
  its visit budget, and retain no references to what it walked (a
  profiler that pins output tensors causes the OOM it diagnoses);
* the **record accumulator** — lazy and async nodes re-enter execute(),
  and the record has to sum time while taking a max of peaks.

Also parses both frontend files and exercises the persistence store
under quickjs, since there is no node binary on this box.
"""

import importlib.util
import json
import os
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PACK = os.path.dirname(HERE)
COMFY = os.path.abspath(os.path.join(PACK, "..", ".."))

failures = []


def check(name, cond, detail=""):
    if cond:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name} {detail}")
        failures.append(name)


def prefer_cpu_without_gpu():
    """Let `import execution` succeed on a machine with no GPU (CI, a laptop).

    ComfyUI's model_management initialises a CUDA device at import unless the
    CLI asked for the CPU, and it only reads the CLI once args parsing is
    enabled — so do both, before anything imports comfy. Leaves a GPU box alone.
    """
    try:
        import torch
        if torch.cuda.is_available():
            return
        sys.path.insert(0, COMFY)
        import comfy.options
        sys.argv = [sys.argv[0], "--cpu"]
        comfy.options.enable_args_parsing()
    except Exception:
        pass    # no ComfyUI importable: [4] reports it


prefer_cpu_without_gpu()


def load_profiler():
    """Load bat_profiler.py standalone.

    Its only package-relative import is the REST module, inside
    install() and already guarded, so a flat load is faithful to what
    ComfyUI does apart from the routes.
    """
    sys.path.insert(0, COMFY)
    spec = importlib.util.spec_from_file_location(
        "bat_profiler_test", os.path.join(PACK, "bat_profiler.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ─────────────────────────────────────────────────────────────────────
print("\n[1] payload walker")
prof = load_profiler()

import torch  # noqa: E402


def t_payload():
    a = torch.zeros((4, 64, 64, 3), dtype=torch.float32)   # 4*64*64*3*4 = 196608
    n, desc = prof.payload_bytes(a)
    check("tensor bytes", n == 196608, f"got {n}")
    check("tensor described", desc and "4x64x64x3" in desc and "float32" in desc, f"got {desc}")

    # ComfyUI hands node inputs as {name: [value, ...]} — nested lists
    # and dicts both have to be walked or IMAGE inputs read as zero.
    nested = {"image": [a], "latent": [{"samples": torch.zeros((1, 4, 8, 8))}]}
    n2, _ = prof.payload_bytes(nested)
    check("nested dict/list walked", n2 == 196608 + 1 * 4 * 8 * 8 * 4, f"got {n2}")

    # Non-tensor scalars are not "transfer" and must not inflate counts.
    n3, _ = prof.payload_bytes({"seed": [12345], "text": ["a prompt string"]})
    check("scalars ignored", n3 == 0, f"got {n3}")

    # Budget: a pathological list must not turn profiling into the
    # bottleneck. 10k one-element tensors, budget is 4000 visits.
    big = [torch.zeros((1,), dtype=torch.uint8) for _ in range(10000)]
    n4, _ = prof.payload_bytes(big)
    check("visit budget enforced", 0 < n4 < 10000, f"got {n4}")

    # Retention: the walker must not keep the objects alive.
    import weakref, gc
    victim = torch.zeros((16, 16))
    ref = weakref.ref(victim)
    prof.payload_bytes([victim])
    del victim
    gc.collect()
    check("retains no references", ref() is None,
          "walker is pinning tensors — this would cause OOMs")


t_payload()

# ─────────────────────────────────────────────────────────────────────
print("\n[2] arming gate")


def t_cuda():
    """The e2e run uses CPU-only core nodes, so VRAM reads zero there and
    proves nothing. Exercise the probes directly instead."""
    if prof._device() is None:
        print("  SKIP  no CUDA device")
        return
    base = prof.cuda_stats(include_device=True)
    check("allocator stats readable", "alloc" in base and "reserved" in base, str(base))
    check("device total readable", base.get("dev_total", 0) > 0, str(base))

    prof.cuda_reset_peak()
    before = prof.cuda_peak()
    big = torch.zeros((256, 1024, 1024), dtype=torch.float16, device="cuda")  # 512 MB
    after_alloc = prof.cuda_stats()
    peak = prof.cuda_peak()
    check("allocation is seen", after_alloc["alloc"] - base["alloc"] >= 512 * 2**20,
          f"delta {after_alloc['alloc'] - base['alloc']}")
    check("peak tracks the allocation", peak - before >= 512 * 2**20,
          f"peak delta {peak - before}")

    del big
    torch.cuda.empty_cache()
    freed = prof.cuda_stats()
    check("release is seen", freed["alloc"] < after_alloc["alloc"],
          f"{freed['alloc']} vs {after_alloc['alloc']}")

    # Peak reset is what makes per-node peaks per-node rather than
    # cumulative; if this silently no-ops every row shows the same number.
    prof.cuda_reset_peak()
    check("peak reset works", prof.cuda_peak() <= freed["alloc"] + 2**20,
          f"peak {prof.cuda_peak()} alloc {freed['alloc']}")

    # And it must honour the run's own setting (per client since 2026-09).
    spike = torch.zeros((128, 1024, 1024), dtype=torch.float16, device="cuda")
    hi = prof.cuda_peak()
    del spike
    torch.cuda.empty_cache()
    prof.cuda_reset_peak(False)
    check("reset_peak=False leaves the counter alone", prof.cuda_peak() == hi,
          f"{prof.cuda_peak()} vs {hi}")


def t_arming():
    check("off by default", prof.CONFIG.default_enabled is False)
    check("unknown client not armed", prof.is_armed("nobody") is False)
    check("no client falls back to default", prof.is_armed(None) is False)

    prof.arm("client-A", True)
    check("armed client recognised", prof.is_armed("client-A") is True)
    check("other client still unarmed", prof.is_armed("client-B") is False,
          "one artist arming must not arm the box")

    prof.arm("client-A", False)
    check("disarm works", prof.is_armed("client-A") is False)

    # Registry must stay bounded — a browser that never comes back
    # should not leak an entry forever.
    for i in range(prof._ARMED_LIMIT + 40):
        prof.arm(f"c{i}", True)
    check("registry bounded", len(prof._armed) <= prof._ARMED_LIMIT,
          f"grew to {len(prof._armed)}")
    prof._armed.clear()


t_arming()


def t_client_config():
    """Measurement settings used to be process-global: one artist turning
    GPU sync off changed how everybody else's runs were measured, and
    /state listed every user's runs with their workflow paths."""
    prof.arm("A", True, {"sync_cuda": False, "sample_hz": 50})
    prof.arm("B", True)
    a, b = prof.client_config("A"), prof.client_config("B")
    check("arming carries this client's settings",
          a["sync_cuda"] is False and a["sample_hz"] == 20.0, str(a))
    check("another client keeps the defaults",
          b["sync_cuda"] is True and b["sample_hz"] == prof.CONFIG.sample_hz_active, str(b))
    check("/config applies to the caller only",
          prof.configure("B", {"reset_peak": False}) is True
          and prof.client_config("B")["reset_peak"] is False
          and prof.client_config("A")["reset_peak"] is True)
    check("an unarmed client has nothing server-side to configure",
          prof.configure("C", {"sync_cuda": False}) is False
          and prof.client_config("C")["sync_cuda"] is True)
    prof.arm("A", True)
    check("re-arming keeps the client's settings", prof.client_config("A")["sync_cuda"] is False)

    # A run freezes its submitter's settings.
    run_a = prof.RunRecord("pa", "A")
    prof.configure("A", {"sync_cuda": True})
    check("a run keeps the settings it started with", run_a.config["sync_cuda"] is False)
    check("the run summary says how it was measured",
          run_a.summary()["config"]["sync_cuda"] is False)

    # /state: the caller's config and the caller's runs, nobody else's.
    run_a.workflow = "wf/a-secret.json"
    run_b = prof.RunRecord("pb", "B")
    run_b.workflow = "wf/b-secret.json"
    prof._history.extend([run_a, run_b])
    try:
        sa = prof.state_payload(None, "A")
        sn = prof.state_payload(None, None)
        check("/state lists only the caller's runs",
              [r["prompt_id"] for r in sa["runs"]] == ["pa"], str(sa["runs"]))
        check("/state leaks no workflow path to an anonymous caller",
              sn["runs"] == [] and "b-secret" not in json.dumps(sn), str(sn["runs"]))
        check("/state reports the caller's own config",
              sa["config"]["sync_cuda"] is True and sa["config"]["enabled"] is True
              and prof.state_payload(None, "B")["config"]["reset_peak"] is False)
        prof._current = run_b
        check("someone else's live run is not reported as current",
              prof.state_payload(None, "A")["current"] is None
              and prof.state_payload(None, "B")["current"] == "pb")
    finally:
        prof._current = None
        prof._history.clear()
        prof._armed.clear()


t_client_config()

# ─────────────────────────────────────────────────────────────────────
print("\n[2b] CUDA probes")


t_cuda()

# ─────────────────────────────────────────────────────────────────────
print("\n[3] record accumulation across re-entries")


def t_records():
    run = prof.RunRecord("p1")
    rec = run.get("7", "KSampler", "7")
    # First entry.
    rec.entries = 1
    rec.duration = 2.0
    rec.ram_start, rec.ram_end = 1000, 3000
    rec.vram_peak = 500
    # Second entry, as a lazy/async node produces.
    rec.entries += 1
    rec.duration += 3.0
    rec.ram_end = 4000
    rec.vram_peak = max(rec.vram_peak, 200)

    d = rec.to_dict()
    check("time sums across entries", d["duration"] == 5.0, f"got {d['duration']}")
    check("delta spans first start to last end", d["ram_delta"] == 3000, f"got {d['ram_delta']}")
    check("peak takes the max", d["vram_peak"] == 500, f"got {d['vram_peak']}")
    check("re-entry count kept", d["entries"] == 2)

    s = run.summary()
    check("summary counts nodes", s["node_count"] == 1)
    cached = run.get("8", "LoadImage", "8")
    cached.cached = True
    s = run.summary()
    check("cached excluded from executed", s["executed_count"] == 1 and s["cached_count"] == 1,
          f"got {s['executed_count']}/{s['cached_count']}")


t_records()

# ─────────────────────────────────────────────────────────────────────
print("\n[3b] sampler thread survives a fork")


def t_sampler_fork():
    """threading's after-fork cleanup calls ``thread._stop()`` on every
    thread but the forking one. The sampler used to keep its stop Event
    in ``self._stop``, shadowing that method: every fork in the process
    logged a TypeError and left the child's thread table half-cleaned.
    Call it exactly the way the cleanup does."""
    import threading
    s = prof.Sampler()
    check("the sampler does not shadow Thread._stop",
          "_stop" not in vars(s) and callable(s._stop)
          and not isinstance(s._stop, threading.Event),
          f"_stop is {type(s._stop).__name__}")
    s.start()
    s.stop()
    try:
        # join() itself calls self._stop() once the thread has ended.
        s.join(5)
        s._stop()          # what threading._after_fork() does to it
        err = None
    except Exception as e:
        err = repr(e)
    check("join and after-fork cleanup can stop the sampler thread", err is None, err or "")
    try:
        alive = s.is_alive()   # also reaches _stop() on an ended thread
    except Exception as e:
        alive = repr(e)
    check("stop() still ends the loop", alive is False, str(alive))


t_sampler_fork()

# ─────────────────────────────────────────────────────────────────────
print("\n[4] hooks install against the real execution module")


def t_install():
    try:
        import execution
    except Exception as e:
        check("import execution", False, f"{e!r}")
        return

    orig_execute = execution.execute
    orig_god = execution.get_output_data
    orig_async = execution.PromptExecutor.execute_async

    ok = prof.install()
    check("install() succeeds", ok is True)
    check("execute wrapped", execution.execute is not orig_execute)
    check("get_output_data wrapped", execution.get_output_data is not orig_god)
    check("execute_async wrapped", execution.PromptExecutor.execute_async is not orig_async)

    # The signatures we depend on must still be the ones we read.
    import inspect
    sig = list(inspect.signature(orig_execute).parameters)
    check("execute arg 3 is current_item", sig[3] == "current_item", f"got {sig[:8]}")
    check("execute arg 6 is prompt_id", sig[6] == "prompt_id", f"got {sig[:8]}")
    gsig = list(inspect.signature(orig_god).parameters)
    check("get_output_data args", gsig[:4] == ["prompt_id", "unique_id", "obj", "input_data_all"],
          f"got {gsig[:4]}")

    # An unarmed prompt must reach the original function untouched.
    import asyncio
    called = {"n": 0}

    async def fake_orig(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):
        called["n"] += 1
        return "passthrough"

    gate = prof._wrap_execute_async(fake_orig)
    res = asyncio.run(gate(types.SimpleNamespace(success=True), {}, "pX",
                           {"client_id": "not-armed"}, []))
    check("unarmed prompt passes through", res == "passthrough" and called["n"] == 1)
    check("unarmed prompt starts no run", prof._current is None,
          "an unarmed client is being profiled")

    prof.arm("armed-client", True)
    seen = {}

    async def fake_orig2(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):
        seen["current"] = prof._current
        return "ok"

    gate2 = prof._wrap_execute_async(fake_orig2)
    asyncio.run(gate2(types.SimpleNamespace(success=True), {}, "pY",
                      {"client_id": "armed-client"}, []))
    check("armed prompt opens a run", seen.get("current") is not None)
    check("run closed at end", prof._current is None)
    check("run archived", any(r.prompt_id == "pY" for r in prof._history))
    prof.arm("armed-client", False)


t_install()

# ─────────────────────────────────────────────────────────────────────
print("\n[4b] failed nodes, async nodes, and who hears about them")


def t_failures():
    """execute() never raises for a failing node — it catches the exception
    (a CUDA OOM included) and returns FAILURE. The profiler used to read
    only exceptions, so the node that OOMed was filed as a cache hit and
    hidden by the panel's default filter. Also covers the per-client
    addressing of events and the fail-safe execute_async signature."""
    import asyncio
    import enum

    class ExecutionResult(enum.Enum):
        SUCCESS = 0
        FAILURE = 1
        PENDING = 2

    class InterruptProcessingException(Exception):
        pass

    class DP:
        def get_node(self, uid):
            return {"class_type": "KSampler", "inputs": {}}

        def get_display_node_id(self, uid):
            return uid

    sent = []
    real_send = prof._send
    prof._send = lambda ev, d, sid=None: sent.append((ev, d, sid))
    saved = (prof._orig_execute, prof._orig_get_output_data)

    def fake_execute(exc):
        async def _execute(server, dynprompt, caches, current_item, extra_data,
                           executed, prompt_id, *rest):
            try:
                await prof._wrapped_get_output_data(prompt_id, current_item, None, {"x": [1]})
            except Exception as ex:
                return (ExecutionResult.FAILURE,
                        {"node_id": current_item, "exception_message": str(ex),
                         "exception_type": type(ex).__name__}, ex)
            return (ExecutionResult.SUCCESS, None, None)
        return _execute

    def raiser(exc):
        async def _god(*a, **k):
            raise exc
        return _god

    try:
        for exc, want_status in ((RuntimeError("CUDA out of memory"), "error"),
                                 (InterruptProcessingException(), "interrupted")):
            sent.clear()
            prof._orig_execute = fake_execute(exc)
            prof._orig_get_output_data = raiser(exc)
            prof.arm("fail-client", True)

            async def orig_async(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):
                await prof._wrapped_execute(None, DP(), None, "7", extra_data, set(),
                                            prompt_id, None, {}, {}, {}, None)

            gate = prof._wrap_execute_async(orig_async)
            asyncio.run(gate(types.SimpleNamespace(success=False), None, "pf",
                             {"client_id": "fail-client"}, []))
            node = [d for e, d, _ in sent if e == "bat.profiler.node"][-1]["node"]
            end = [d for e, d, _ in sent if e == "bat.profiler.run" and d["phase"] == "end"][-1]
            check(f"{want_status}: the failing node is an error row, not a cache hit",
                  node["error"] is True and node["cached"] is False, f"got {node}")
            check(f"{want_status}: run status and run.error name the node",
                  end["run"]["status"] == want_status
                  and (end["run"]["error"] or {}).get("node_id") == "7",
                  f"got {end['run']['status']} {end['run']['error']}")
            check(f"{want_status}: every event goes to the submitting client only",
                  sent and all(sid == "fail-client" for _, _, sid in sent),
                  f"sids={[sid for _, _, sid in sent]}")
            prof.arm("fail-client", False)

        # The GPU sync follows the submitting client's own setting.
        seen_sync = []
        real_sync = prof.cuda_sync
        prof.cuda_sync = lambda enabled=None: seen_sync.append(enabled)
        try:
            async def ok_god(*a, **k):
                return ([], {}, False, False)
            prof._orig_get_output_data = ok_god
            for cid, cfg in (("nosync", {"sync_cuda": False}), ("sync", {})):
                prof.arm(cid, True, cfg)

                async def orig_async(self, prompt, prompt_id, extra_data={}, execute_outputs=[]):
                    await prof._wrapped_execute(None, DP(), None, "7", extra_data, set(),
                                                prompt_id, None, {}, {}, {}, None)
                asyncio.run(prof._wrap_execute_async(orig_async)(
                    types.SimpleNamespace(success=True), None, "ps-" + cid,
                    {"client_id": cid}, []))
                prof.arm(cid, False)
        finally:
            prof.cuda_sync = real_sync
        check("each run syncs the GPU per its own client's setting",
              seen_sync == [False, False, True, True], f"got {seen_sync}")

        # An upstream signature change must not become a TypeError for
        # every prompt on the box.
        async def orig_new_sig(self, prompt, prompt_id, extra_data={}, execute_outputs=[],
                               extra=None, *, flag=False):
            return ("through", extra, flag)

        res = asyncio.run(prof._wrap_execute_async(orig_new_sig)(
            types.SimpleNamespace(success=True), {}, "pz", {"client_id": "nobody"}, [],
            "x", flag=True))
        check("execute_async wrapper forwards arguments it does not know",
              res == ("through", "x", True), f"got {res}")
    finally:
        prof._send = real_send
        prof._orig_execute, prof._orig_get_output_data = saved


t_failures()

# ─────────────────────────────────────────────────────────────────────
print("\n[4c] REST routes")


class FakeServer:
    """Stands in for ``server.PromptServer`` while a test needs one: a
    real aiohttp route table to register on, and the socket map
    (client_id -> websocket) core keeps of connected browsers."""
    def __init__(self):
        from aiohttp import web
        self.routes = web.RouteTableDef()
        self.sockets = {}

    def send_sync(self, *a, **k):
        pass


class fake_server_module:
    """Swap a stub ``server`` module in for the duration of a block."""
    def __init__(self, inst):
        self.inst = inst

    def __enter__(self):
        self.saved = sys.modules.get("server")
        mod = types.ModuleType("server")
        mod.PromptServer = types.SimpleNamespace(instance=self.inst)
        sys.modules["server"] = mod
        return self.inst

    def __exit__(self, *exc):
        if self.saved is None:
            sys.modules.pop("server", None)
        else:
            sys.modules["server"] = self.saved


def load_api(srv):
    """Load bat_profiler_api.py against ``prof`` and a fake server, and
    return its handlers by path. It imports the profiler package-relative,
    so give it a throwaway package whose bat_profiler is the module under
    test."""
    pkg = types.ModuleType("batprof_pkg")
    pkg.__path__ = [PACK]
    pkg.bat_profiler = prof
    sys.modules["batprof_pkg"] = pkg
    sys.modules["batprof_pkg.bat_profiler"] = prof
    with fake_server_module(srv):
        spec = importlib.util.spec_from_file_location(
            "batprof_pkg.bat_profiler_api", os.path.join(PACK, "bat_profiler_api.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return {(r.method, r.path): r.handler for r in srv.routes}


def call(handler, query=None, match=None, body=None):
    """Run a route handler on a minimal request; returns (status, json)."""
    import asyncio

    async def read_json():
        return body
    req = types.SimpleNamespace(query=query or {}, match_info=match or {},
                                can_read_body=body is not None, json=read_json)
    res = asyncio.run(handler(req))
    return res.status, json.loads(res.text)


API_SRV = FakeServer()
API = load_api(API_SRV)


def t_state_starts_nothing():
    """Every page load calls /state, panel open or not. It used to count
    as a subscription and start the sampler thread for anyone who opened
    ComfyUI — the docstrings promise a box where nobody profiles has no
    profiler thread at all."""
    saved, saved_sub = prof._sampler, prof._last_subscribe
    prof._sampler, prof._last_subscribe = None, 0.0
    try:
        st, body = call(API[("GET", "/bat/profiler/state")], {"client_id": "page-load"})
        check("/state answers", st == 200 and "config" in body, f"{st} {body}")
        check("/state does not start the sampler", prof._sampler is None,
              "opening ComfyUI started a profiler thread")
        check("/state is not a live-stream subscription", not prof._has_subscriber())
        st, _ = call(API[("POST", "/bat/profiler/subscribe")])
        check("/subscribe (an open panel) does start it",
              st == 200 and prof._sampler is not None and prof._sampler.is_alive())
        first = prof._sampler
        first.stop()
        first.join(5)
        prof._sampler = None
        prof.arm("arming-client", True)
        check("arming starts it too", prof._sampler is not None and prof._sampler.is_alive())
        prof.arm("arming-client", False)
    finally:
        if prof._sampler is not None and prof._sampler is not saved:
            prof._sampler.stop()
            prof._sampler.join(5)
        prof._sampler, prof._last_subscribe = saved, saved_sub


t_state_starts_nothing()


def t_run_route_owner():
    """/run/{id} is the catch-up path the panel uses after a dropped socket
    or a reload. It skipped the client check /state has, so any browser
    could read anybody's run — workflow path included — by id."""
    mine = prof.RunRecord("pr-a", "A")
    mine.workflow = "wf/a-secret.json"
    mine.ended, mine.status = mine.started + 1, "ok"
    prof._history.append(mine)
    route = API[("GET", "/bat/profiler/run/{prompt_id}")]
    try:
        st, body = call(route, {"client_id": "A"}, {"prompt_id": "pr-a"})
        check("/run serves the caller's own run",
              st == 200 and body.get("prompt_id") == "pr-a" and body.get("status") == "ok",
              f"{st} {body}")
        st, body = call(route, {"client_id": "B"}, {"prompt_id": "pr-a"})
        check("/run refuses another client's run", st == 404 and "a-secret" not in json.dumps(body),
              f"{st} {body}")
        st, body = call(route, {}, {"prompt_id": "pr-a"})
        check("/run refuses a caller with no client id", st == 404, f"{st} {body}")
    finally:
        prof._history.clear()


t_run_route_owner()


def t_armed_eviction():
    """The armed registry holds _ARMED_LIMIT browsers and used to drop the
    oldest arming. Closed tabs never disarm, so on a server up for weeks it
    filled with dead tabs and then dropped a still-open browser — whose
    panel went on saying "Profiling" while nothing was recorded."""
    srv = FakeServer()
    saved = dict(prof._armed)
    limit = prof._ARMED_LIMIT
    subscribe = API[("POST", "/bat/profiler/subscribe")]

    def fill(names):
        prof._armed.clear()
        for i, n in enumerate(names):
            prof._armed[n] = {"t": 1000.0 + i, "config": prof._default_client_config()}

    try:
        with fake_server_module(srv):
            # Oldest arming is a browser that is still open; the second
            # oldest is a tab closed long ago.
            names = ["still-open", "closed-tab"] + [f"c{i}" for i in range(limit - 2)]
            fill(names)
            srv.sockets = {n: object() for n in names if n != "closed-tab"}
            srv.sockets["newcomer"] = object()
            prof.arm("newcomer", True)
            check("a closed tab is pruned before an open browser is evicted",
                  "closed-tab" not in prof._armed and prof.is_armed("still-open")
                  and prof.is_armed("newcomer") and len(prof._armed) <= limit,
                  f"armed: still-open={prof.is_armed('still-open')} "
                  f"closed-tab={'closed-tab' in prof._armed} n={len(prof._armed)}")

            # Everyone connected: the least recently *seen* goes, and an
            # open panel's heartbeat counts as being seen.
            names = ["panel-open"] + [f"d{i}" for i in range(limit - 1)]
            fill(names)
            srv.sockets = {n: object() for n in names + ["newcomer2"]}
            st, body = call(subscribe, body={"client_id": "panel-open"})
            check("a heartbeat reports the browser armed", st == 200 and body.get("armed") is True,
                  f"{st} {body}")
            prof.arm("newcomer2", True)
            check("a browser whose panel heartbeats is not the one evicted",
                  prof.is_armed("panel-open") and not prof.is_armed("d0")
                  and len(prof._armed) <= limit,
                  f"panel-open={prof.is_armed('panel-open')} d0={prof.is_armed('d0')}")
            st, body = call(subscribe, body={"client_id": "d0"})
            check("a dropped browser hears it is no longer armed",
                  body.get("armed") is False, str(body))
            st, body = call(subscribe)
            check("an older panel's empty heartbeat still works", st == 200 and body.get("ok"),
                  str(body))

        # No server to ask (API-only use, tests): still bounded, by age.
        with fake_server_module(None):
            fill([f"e{i}" for i in range(limit)])
            prof.arm("e-new", True)
            check("without a socket list the registry stays bounded",
                  len(prof._armed) <= limit and prof.is_armed("e-new"))
    finally:
        prof._armed.clear()
        prof._armed.update(saved)


t_armed_eviction()

# ─────────────────────────────────────────────────────────────────────
print("\n[5] frontend")


def t_frontend():
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return

    web = os.path.join(PACK, "web")

    def parse_only(path):
        """Parse without executing: wrap the body in a function that is
        never called. ESM syntax is illegal there, so strip it first."""
        src = open(os.path.join(web, path)).read()
        lines = []
        for ln in src.splitlines():
            if ln.startswith("import "):
                continue          # ESM import — illegal inside a function
            if ln.startswith("export "):
                ln = ln[len("export "):]   # keep the declaration itself
            lines.append(ln)
        body = "\n".join(lines)
        ctx = quickjs.Context()
        try:
            ctx.eval("(function(){" + body + "\n})")
            return None
        except Exception as e:
            return str(e)

    for f in ("bat_profiler_store.js", "bat_profiler.js"):
        err = parse_only(f)
        check(f"{f} parses", err is None, err or "")

    # Exercise the store for real against a stub localStorage.
    src = open(os.path.join(web, "bat_profiler_store.js")).read()
    src = src.replace("export class", "class").replace("export function", "function")
    src = src.replace("export const", "const")
    ctx = quickjs.Context()
    ctx.eval("""
      var _store = {};
      var localStorage = {
        getItem: function(k){ return (k in _store) ? _store[k] : null; },
        setItem: function(k,v){ _store[k] = String(v); },
        removeItem: function(k){ delete _store[k]; }
      };
      var setTimeout = function(fn){ return 0; };
      var clearTimeout = function(){};
    """)
    ctx.eval(src)

    ctx.eval("""
      var s = new ProfilerStore(localStorage);
      s.beginRun("wf/alpha.json", {prompt_id:"r1", started: 100});
      s.upsertNode("r1", {node_id:"3", class_type:"KSampler", duration:5}, "Sampler");
      s.beginRun("wf/beta.json",  {prompt_id:"r2", started: 200});
      s.upsertNode("r2", {node_id:"9", class_type:"VAEDecode", duration:1}, "Decode");
    """)
    a = ctx.eval('JSON.stringify(s.listRuns("wf/alpha.json").map(r=>r.prompt_id))')
    b = ctx.eval('JSON.stringify(s.listRuns("wf/beta.json").map(r=>r.prompt_id))')
    check("per-workflow isolation", a == '["r1"]' and b == '["r2"]', f"alpha={a} beta={b}")

    n = ctx.eval('Object.keys(s.listRuns("wf/alpha.json")[0].nodes).length')
    check("node filed into its own run", n == 1, f"got {n}")

    # Retention: the oldest run drops once the cap is hit.
    ctx.eval("""
      for (var i=0;i<10;i++) s.beginRun("wf/gamma.json", {prompt_id:"g"+i, started:i});
    """)
    g = ctx.eval('s.listRuns("wf/gamma.json").length')
    check("run retention capped", g == ctx.eval("MAX_RUNS_PER_WORKFLOW"), f"got {g}")
    newest = ctx.eval('s.listRuns("wf/gamma.json")[0].prompt_id')
    check("newest run kept first", newest == "g9", f"got {newest}")

    # Sample decimation must halve resolution, not truncate the head:
    # a long run has to keep its whole shape.
    ctx.eval("""
      s.beginRun("wf/delta.json", {prompt_id:"d1", started:0});
      var many = []; for (var i=0;i<2000;i++) many.push({t:i, ram:i});
      s.pushSamples("d1", many);
    """)
    cnt = ctx.eval('s.findRun("d1").run.samples.length')
    first = ctx.eval('s.findRun("d1").run.samples[0].t')
    last = ctx.eval('s.findRun("d1").run.samples[s.findRun("d1").run.samples.length-1].t')
    check("samples decimated not truncated",
          cnt <= ctx.eval("MAX_SAMPLES_PER_RUN") and first == 0 and last >= 1990,
          f"n={cnt} first={first} last={last}")

    # Persistence: a flush must survive a fresh store over the same
    # storage — this is the crash-survival path.
    ctx.eval("s.flush(); var s2 = new ProfilerStore(localStorage);")
    revived = ctx.eval('JSON.stringify(s2.listRuns("wf/alpha.json").map(r=>r.prompt_id))')
    check("survives a reload", revived == '["r1"]', f"got {revived}")

    # A workflow with no runs must not see anyone else's.
    empty = ctx.eval('s2.listRuns("wf/never-run.json").length')
    check("unknown workflow is empty", empty == 0, f"got {empty}")


t_frontend()


def t_store_budget():
    """The run and workflow counts alone let the store grow to ~30 MB, six
    times the ~5 MB origin quota it shares with ComfyUI's drafts. Four or
    five profiled workflows filled it, and the quota fallback then dropped
    half the workflows — the crash record included, which is the one thing
    the store exists to keep."""
    print("\nbrowser store stays inside its byte budget")
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return
    src = open(os.path.join(PACK, "web", "bat_profiler_store.js")).read()
    src = src.replace("export class", "class").replace("export function", "function")
    src = src.replace("export const", "const")
    budget = 1_000_000      # ~2 MB as browsers count it (UTF-16)

    def store_ctx(quota="Infinity"):
        ctx = quickjs.Context()
        ctx.eval("""
          var QUOTA = %s;
          var _store = {};
          function sizeOf(pred) {
            var n = 0;
            for (var k in _store) if (pred(k)) n += k.length + _store[k].length;
            return n;
          }
          // Throws like a browser at the origin quota, counting every key.
          var localStorage = {
            getItem: function(k){ return (k in _store) ? _store[k] : null; },
            setItem: function(k, v){
              v = String(v);
              var old = (k in _store) ? k.length + _store[k].length : 0;
              if (sizeOf(function(){ return true; }) - old + k.length + v.length > QUOTA)
                throw new Error("QuotaExceededError");
              _store[k] = v;
            },
            removeItem: function(k){ delete _store[k]; }
          };
          var setTimeout = function(fn){ return 0; };
          var clearTimeout = function(){};
          function profUsed() {
            return sizeOf(function(k){ return k.indexOf("bat.profiler.") === 0; });
          }
          // A heavy run: 200 node records and a full sample buffer, ~200k chars.
          function fatNodes() {
            var o = {};
            for (var i = 0; i < 200; i++) o[String(i)] = {node_id: String(i),
              class_type: "KSampler", duration: 1.5, ram_peak: 123456789,
              vram_peak: 987654321, bytes_out: 1234567, desc_out: "81x1024x1024x3 float32",
              pad: "x".repeat(300)};
            return o;
          }
          function fatSamples(started) {
            var smp = [];
            for (var j = 0; j < 900; j++) smp.push({t: started + j * 0.2, ram: 8e9 + j,
              sys: 2e10 + j, sys_total: 1.3e11, vram: 1e9 + j, res: 1.2e9, node: "7"});
            return smp;
          }
          function fatRun(s, wf, pid, started, status) {
            s.beginRun(wf, {prompt_id: pid, started: started});
            var nodes = fatNodes();
            for (var k in nodes) s.upsertNode(pid, nodes[k], "Node " + k);
            s.pushSamples(pid, fatSamples(started));
            if (status) s.endRun(pid, {status: status, ended: started + 60});
          }
          function has(s, wf, pid) {
            return s.listRuns(wf).some(function(r){ return r.prompt_id === pid; });
          }
        """ % quota)
        ctx.eval(src)
        return ctx

    # Five workflows, eight heavy runs each; run 20 is a crash, the newest
    # (39) is still running.
    ctx = store_ctx()
    ctx.eval("""
      var s = new ProfilerStore(localStorage);
      for (var i = 0; i < 40; i++)
        fatRun(s, "wf/w" + (i % 5), "p" + i, 1000 + i * 100,
               i === 39 ? null : (i === 20 ? "error" : "ok"));
      s.flush();
      var s2 = new ProfilerStore(localStorage);
    """)
    used = ctx.eval("profUsed()")
    check("many heavy runs stay under ~2 MB", used <= budget, f"{used} chars stored")
    check("the newest run is kept", ctx.eval('has(s2, "wf/w4", "p39")'))
    check("the newest crash record is kept", ctx.eval('has(s2, "wf/w0", "p20")'))
    check("the oldest runs go first", not ctx.eval('has(s2, "wf/w1", "p1")')
          and ctx.eval('has(s2, "wf/w3", "p38")'))

    # The origin quota is shared: here ComfyUI's drafts already hold
    # 500k, so it runs out before our own budget does. The crash (a run
    # that never ended — an OOM kill) is in the least recently used
    # workflow, which is exactly what halving the workflows threw away.
    ctx = store_ctx(quota=1_200_000)
    ctx.eval("""
      _store["Comfy.Workflow.Drafts"] = "d".repeat(500000);
      var s = new ProfilerStore(localStorage);
      fatRun(s, "wf/crash", "c0", 500, null);
      var threw = null;
      try {
        for (var i = 0; i < 8; i++) fatRun(s, "wf/other" + i, "o" + i, 1000 + i * 100, "ok");
        s.flush();
      } catch (e) { threw = String(e); }
      var s2 = new ProfilerStore(localStorage);
    """)
    check("a full origin quota does not throw", ctx.eval("threw") is None, str(ctx.eval("threw")))
    check("quota pressure keeps the crash record", ctx.eval('has(s2, "wf/crash", "c0")'))
    check("quota pressure keeps the newest run", ctx.eval('has(s2, "wf/other7", "o7")'))
    check("other packs' keys are left alone",
          ctx.eval('(_store["Comfy.Workflow.Drafts"] || "").length') == 500000)

    # Retro-compat: v1 kept every run of a workflow in one key. Its data
    # must still load (and then fit the budget), crash record included.
    ctx = store_ctx()
    ctx.eval("""
      var v1 = {workflows: {}};
      for (var w = 0; w < 3; w++) {
        var wf = "wf/old" + w, runs = [];
        for (var r = 5; r >= 0; r--) {
          var t = 100 + w * 10 + r;
          runs.push({prompt_id: "v" + w + "_" + r, workflow: wf, started: t,
                     ended: (w === 0 && r === 1) ? null : t + 5,
                     status: (w === 0 && r === 1) ? "lost" : "ok",
                     baseline: {}, config: null, nodes: fatNodes(),
                     order: [], samples: fatSamples(t), titles: {}});
        }
        var bk = "bat.profiler.v1.wf." + hashKey(wf);
        _store[bk] = JSON.stringify({workflow: wf, runs: runs});
        v1.workflows[wf] = {seen: w, bucket: bk};
      }
      _store["bat.profiler.v1.index"] = JSON.stringify(v1);
      var before = profUsed();
      var s = new ProfilerStore(localStorage);
      var old2 = s.listRuns("wf/old2").map(function(r){ return r.prompt_id; });
      var s2 = new ProfilerStore(localStorage);
    """)
    check("v1 data loads without error",
          ctx.eval("old2.length") > 0 and ctx.eval('old2[0]') == "v2_5",
          ctx.eval("JSON.stringify(old2)"))
    check("v1 data is brought under the budget",
          ctx.eval("profUsed()") <= budget,
          f"{ctx.eval('before')} -> {ctx.eval('profUsed()')} chars")
    check("v1 crash record survives the move", ctx.eval('has(s2, "wf/old0", "v0_1")'))


t_store_budget()

# ─────────────────────────────────────────────────────────────────────
print("\n[5b] queuePrompt passthrough")


def t_queue_passthrough():
    """The profiler wraps `api.queuePrompt`, which every queue on the box
    goes through — so the wrapper must be transparent.

    It was not. Declared `(number, prompt)`, it dropped the third
    argument, which is where the frontend puts `partialExecutionTargets`
    (the per-node play button) and `previewMethod`. The backend then saw
    a plain full queue and cooked the WHOLE graph — API nodes included —
    on every single-node run, for anyone who merely had the pack in
    custom_nodes. Reported from the wild 2026-09-15.

    So this runs the shipped IIFE verbatim against a recording stub and
    asserts every argument survives. Arity is the thing under test: a
    fixed-arity wrapper must fail here, and so must the next core
    signature that grows a parameter."""
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return

    src = open(os.path.join(PACK, "web", "bat_profiler.js")).read()

    # Pull the wrapper out of the shipped file rather than restating it,
    # so the test cannot drift away from what actually ships.
    start = src.index("(function patchQueuePrompt() {")
    end = src.index("})();", start) + len("})();")
    iife = src[start:end]

    ctx = quickjs.Context()
    ctx.eval("""
      var seen = null;
      var claims = 0;
      var nextId = 0;
      var api = {
        queuePrompt: function () {
          seen = Array.prototype.slice.call(arguments);
          nextId++;
          return Promise.resolve({prompt_id: "p" + nextId});
        },
        fetchApi: function (url) {
          if (url === "/bat/profiler/claim") claims++;
          return Promise.resolve({});
        }
      };
      var pendingClaims = new Map();
      var state = {config: {enabled: true}};
      function currentKey() { return "wf/x.json"; }
    """)
    ctx.eval(iife)
    # quickjs has no event loop, but the stub's promise is already
    # resolved, so the await resumes on the first job-queue drain.
    ctx.eval("""
      api.queuePrompt(0, {output:{}, workflow:{}},
                      {partialExecutionTargets:["7"], previewMethod:"latent2rgb"});
    """)

    n = ctx.eval("seen === null ? -1 : seen.length")
    check("all three arguments forwarded", n == 3, f"got {n}")
    targets = ctx.eval("seen === null ? 'null' : JSON.stringify(seen[2])")
    check("partialExecutionTargets survives the wrapper",
          targets == '{"partialExecutionTargets":["7"],"previewMethod":"latent2rgb"}',
          f"got {targets}")
    check("wrapper marks itself, so it installs once",
          ctx.eval("api.queuePrompt.__batProfiler === true"))

    def drain():
        while ctx.execute_pending_job():
            pass

    drain()
    check("an armed browser claims its prompt",
          ctx.eval("claims") == 1 and ctx.eval("pendingClaims.size") == 1,
          f"claims={ctx.eval('claims')} map={ctx.eval('pendingClaims.size')}")

    # Disarmed, nothing is ever profiled, so nothing may be claimed: no
    # run-end would ever arrive to clear the entry again.
    ctx.eval("state.config.enabled = false; api.queuePrompt(0, {});")
    drain()
    check("a disarmed browser claims nothing",
          ctx.eval("claims") == 1 and ctx.eval("pendingClaims.size") == 1,
          f"claims={ctx.eval('claims')} map={ctx.eval('pendingClaims.size')}")

    ctx.eval("state.config.enabled = true; for (var i = 0; i < 200; i++) api.queuePrompt(0, {});")
    drain()
    check("pending claims stay bounded",
          ctx.eval("pendingClaims.size") <= 64 and ctx.eval(f"pendingClaims.has('p{202}')"),
          f"size={ctx.eval('pendingClaims.size')}")


t_queue_passthrough()


def t_subgraph_titles():
    """1.58 sends `executing` as a bare id string, "12:4" inside a subgraph.
    The handler looked the node up with getNodeById(Number(id)) — NaN — so the
    crash report's in-flight node had no title and no class. It now goes
    through resolveNode, which falls back to the containing node."""
    print("\nin-flight node inside a subgraph")
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return
    src = open(os.path.join(PACK, "web", "bat_profiler.js")).read()
    rn = src[src.index("function resolveNode(rec) {"):]
    rn = rn[:rn.index("\n}\n") + 3]
    h = src[src.index('api.addEventListener("executing", (ev) => {'):]
    h = h[:h.index("\n});\n") + 5]
    ctx = quickjs.Context()
    ctx.eval("""
      var listeners = {};
      var api = { addEventListener(t, f) { listeners[t] = f; } };
      var nodes = { 12: { title: "Denoise block", type: "Subgraph" },
                    7: { title: "KSampler", type: "KSampler" } };
      var app = { graph: { getNodeById(id) { return nodes[id] || null; } } };
      var run = {};
      var state = { liveRun: "p1" };
      var store = { findRun() { return { run: run, wfKey: "w" }; }, markDirty() {} };
    """)
    ctx.eval(rn)
    ctx.eval(h)
    ctx.eval('listeners.executing({ detail: "12:4" })')
    check("a subgraph id resolves to its container's title",
          ctx.eval("run.inflight && run.inflight.title") == "Denoise block",
          str(ctx.eval("JSON.stringify(run.inflight)")))
    ctx.eval('listeners.executing({ detail: "7" })')
    check("a top-level id still resolves to the node itself",
          ctx.eval("run.inflight.title") == "KSampler" and ctx.eval("run.inflight.class_type") == "KSampler")


t_subgraph_titles()


def t_live_run_catch_up():
    """The crash report blamed the wrong run in two ways. A "run ended"
    message lost with a dropped socket left `liveRun` set, so the next run
    relabelled the finished one "lost" — an OOM kill, as far as the report
    was concerned. And after a reload mid-run `liveRun` was never restored,
    so core's `executing` events had no run to land in and a run killed
    from then on had an empty "DIED IN". The real panel functions run here
    against the real store, a stub localStorage and a scripted backend."""
    print("\nlive run survives a dropped socket and a reload")
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return
    src = open(os.path.join(PACK, "web", "bat_profiler.js")).read()

    def slice_fn(name):
        """A top-level function, sliced out (async included), or "" if
        this version of the panel has no such function."""
        i = src.find(f"\nfunction {name}(")
        if i < 0:
            i = src.find(f"\nasync function {name}(")
        if i < 0:
            return ""
        j = src.index("{", src.index(")", i))
        depth, k = 0, j
        while True:
            depth += {"{": 1, "}": -1}.get(src[k], 0)
            if depth == 0:
                break
            k += 1
        return src[i + 1:k + 1]

    store_src = open(os.path.join(PACK, "web", "bat_profiler_store.js")).read()
    store_src = store_src.replace("export class", "class").replace(
        "export function", "function").replace("export const", "const")
    h = src[src.index('api.addEventListener("executing", (ev) => {'):]
    h = h[:h.index("\n});\n") + 5]
    caught = [ln for ln in src.splitlines() if ln.startswith("const caughtUp")]

    def page():
        ctx = quickjs.Context()
        ctx.eval("""
          var _store = {};
          var localStorage = {
            getItem: function(k){ return (k in _store) ? _store[k] : null; },
            setItem: function(k, v){ _store[k] = String(v); },
            removeItem: function(k){ delete _store[k]; }
          };
          var setTimeout = function(){ return 0; };
          var clearTimeout = function(){};
          var ROUTES = {}, calls = [], listeners = {};
          var api = {
            clientId: "me",
            addEventListener: function(t, f){ listeners[t] = f; },
            fetchApi: function(url) {
              calls.push(url);
              var path = url.split("?")[0];
              var body = ROUTES[path];
              return Promise.resolve({ ok: body !== undefined, status: body === undefined ? 404 : 200,
                                       json: function(){ return Promise.resolve(body); } });
            }
          };
          var app = { graph: { getNodeById: function(){ return null; } } };
          var state = { liveRun: null, backendCurrent: null, config: { enabled: true },
                        measure: {}, capabilities: {}, wfKey: "wf/a" };
          var pendingClaims = new Map();
          var armOnFirstStatus = false, stateOnFirstStatus = false;
          function currentKey() { return "wf/current"; }
          function scheduleRender() {}
          async function restoreArming() {}
        """)
        ctx.eval(store_src)
        ctx.eval("var store = new ProfilerStore(localStorage);")
        for fn in ("clientId", "resolveNode", "keyForRun", "reconcileRuns", "fetchState",
                   "resyncArming", "runUrl", "fileNodes", "adoptRun", "catchUpRun"):
            code = slice_fn(fn)
            if code:
                ctx.eval(code)
        for ln in caught:
            ctx.eval(ln)
        ctx.eval(h)
        return ctx

    def drain(ctx):
        while ctx.execute_pending_job():
            pass

    def status(ctx, pid):
        return ctx.eval(f'(function(){{ var h = store.findRun("{pid}"); return h ? h.run.status : "missing"; }})()')

    # 1. The socket drops while p1 finishes, so its end message never
    #    arrives. On reconnect the server says nothing is executing.
    ctx = page()
    ctx.eval("""
      store.beginRun("wf/a", {prompt_id: "p1", started: 100});
      state.liveRun = "p1";
      ROUTES["/bat/profiler/state"] = {current: null, config: {enabled: true}, capabilities: {}};
      ROUTES["/bat/profiler/run/p1"] = {prompt_id: "p1", status: "ok", started: 100, ended: 160,
        nodes: [{node_id: "9", class_type: "VAEDecode", duration: 1}]};
      resyncArming();                                   // the "reconnected" handler
    """)
    drain(ctx)
    # The next run starts, as the bat.profiler.run start handler does it.
    ctx.eval("""
      store.beginRun("wf/a", {prompt_id: "p2", started: 200});
      state.liveRun = "p2";
      reconcileRuns(store.listRuns("wf/a"));
    """)
    drain(ctx)
    check("a run whose end message was lost is filed as finished, not lost",
          status(ctx, "p1") == "ok", f"got {status(ctx, 'p1')}")
    check("... with the records it missed",
          ctx.eval('!!(store.findRun("p1") && store.findRun("p1").run.nodes["9"])'))
    check("the catch-up asks for this client's run only",
          ctx.eval('calls.some(function(u){ return u.indexOf("/bat/profiler/run/p1?client_id=me") === 0; })'),
          ctx.eval("JSON.stringify(calls)"))
    check("the new run is the live one", ctx.eval("state.liveRun") == "p2")

    # 2. The server was restarted (OOM-killed) meanwhile: it does not
    #    know the run, so it really is lost.
    ctx = page()
    ctx.eval("""
      store.beginRun("wf/a", {prompt_id: "p5", started: 500});
      state.liveRun = "p5";
      ROUTES["/bat/profiler/state"] = {current: null, config: {enabled: true}, capabilities: {}};
      resyncArming();
    """)
    drain(ctx)
    ctx.eval('reconcileRuns(store.listRuns("wf/a"));')
    drain(ctx)
    check("a run the restarted server never heard of is still lost",
          status(ctx, "p5") == "lost" and ctx.eval("state.liveRun") is None,
          f"status {status(ctx, 'p5')}, liveRun {ctx.eval('state.liveRun')}")

    # 3. Reload mid-run: the page wrote p3 down, then reloaded. The new
    #    page's store has nothing loaded, and /state says p3 is executing.
    ctx = page()
    ctx.eval("""
      store.beginRun("wf/b", {prompt_id: "p3", started: 300});
      store.flush();
      store = new ProfilerStore(localStorage);          // the reload
      ROUTES["/bat/profiler/state"] = {current: "p3", config: {enabled: true}, capabilities: {}};
      fetchState();
    """)
    drain(ctx)
    check("a reload mid-run restores the live run", ctx.eval("state.liveRun") == "p3",
          str(ctx.eval("state.liveRun")))
    ctx.eval('listeners.executing({ detail: "42" })')
    check("the node executing after the reload is recorded for DIED IN",
          ctx.eval('(function(){ var h = store.findRun("p3");'
                   ' return h && h.run.inflight ? h.run.inflight.node_id : null; })()') == "42")
    check("... in the run it belongs to, not a duplicate",
          ctx.eval('store.listRuns("wf/b").length') == 1
          and ctx.eval('store.listRuns("wf/current").length') == 0)

    # 4. Reload mid-run before the page wrote anything: catch up from the
    #    server's copy.
    ctx = page()
    ctx.eval("""
      ROUTES["/bat/profiler/state"] = {current: "p4", config: {enabled: true}, capabilities: {}};
      ROUTES["/bat/profiler/run/p4"] = {prompt_id: "p4", status: "running", started: 400,
        ended: null, workflow: "wf/c", baseline: {}, samples: [{t: 400.2, ram: 1}],
        nodes: [{node_id: "1", class_type: "LoadImage", duration: 0.1}]};
      fetchState();
    """)
    drain(ctx)
    check("a live run the page never stored is fetched from the server",
          ctx.eval('(function(){ var h = store.findRun("p4"); return !!h && h.wfKey === "wf/c"'
                   ' && !!h.run.nodes["1"] && h.run.samples.length === 1; })()')
          and ctx.eval("state.liveRun") == "p4")


t_live_run_catch_up()

# ─────────────────────────────────────────────────────────────────────
print("\n[6] crash report")


def t_report():
    """The report exists for one scenario: the process was OOM-killed, so
    nothing raised, nothing was logged, and all that survives is what the
    browser had already written down. Build that scenario and check the
    report reaches the right verdict."""
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return

    web = os.path.join(PACK, "web")
    src = open(os.path.join(web, "bat_profiler_report.js")).read()
    src = src.replace("export function", "function").replace("export const", "const")
    ctx = quickjs.Context()
    ctx.eval(src)

    GB = 1024 ** 3
    # 24 GB card, 128 GB box. A sampler climbs and the box dies.
    samples = []
    for i in range(60):
        s = {
            "t": 1000.0 + i * 0.2,
            "ram": int(8 * GB + i * 0.9 * GB),
            "sys": int(20 * GB + i * 1.7 * GB),
            "sys_total": 128 * GB,
            "vram": int(1 * GB + i * 0.38 * GB),
            "res": int(1.2 * GB + i * 0.40 * GB),
            "node": "12" if i < 20 else "42",
        }
        if i % 5 == 0:
            s["dev_total"] = 24 * GB
        samples.append(s)

    run = {
        "prompt_id": "abc", "workflow": "wf/wan.json",
        "started": 1000.0, "ended": None, "status": "lost",
        "lastSeen": 1012.0,
        "baseline": {"sys": 20 * GB, "sys_total": 128 * GB,
                     "vram": 1 * GB, "dev_total": 24 * GB},
        "samples": samples,
        "titles": {"12": "Load Plates", "42": "WanVideo Sampler"},
        # 42 started and never completed — it is the suspect.
        "inflight": {"node_id": "42", "title": "WanVideo Sampler",
                     "class_type": "WanVideoSampler", "t": 1004.0},
        "nodes": {
            "12": {"node_id": "12", "class_type": "VHS_LoadVideo", "duration": 3.9,
                   "vram_peak": 2 * GB, "vram_delta": int(1.5 * GB),
                   "ram_peak": 14 * GB, "ram_delta": int(6 * GB),
                   "bytes_out": int(9.4 * GB), "desc_out": "81x1024x1024x3 float32",
                   "io_read": int(4.2 * GB), "io_write": 0,
                   "cached": False, "skipped": False, "entries": 1},
            "13": {"node_id": "13", "class_type": "ImageResize", "duration": 1.2,
                   "vram_peak": int(0.4 * GB), "vram_delta": int(0.3 * GB),
                   "ram_peak": 15 * GB, "ram_delta": int(2.1 * GB),
                   "bytes_out": int(2.1 * GB), "desc_out": "81x512x512x3 float32",
                   "cached": False, "skipped": False, "entries": 1},
            "14": {"node_id": "14", "class_type": "CLIPTextEncode", "duration": 0.3,
                   "vram_peak": int(0.2 * GB), "vram_delta": 0,
                   "ram_peak": 15 * GB, "ram_delta": 0, "bytes_out": 1024,
                   "cached": True, "skipped": False, "entries": 0},
        },
    }
    system = {
        "system": {"ram_total": 128 * GB, "comfyui_version": "0.33.0",
                   "pytorch_version": "2.9.1+cu128",
                   "argv": ["main.py", "--port", "8188", "--reserve-vram", "2"]},
        "devices": [{"name": "NVIDIA RTX A5000", "vram_total": 24 * GB}],
    }

    ctx.eval("var RUN = " + json.dumps(run) + ";")
    ctx.eval("var SYS = " + json.dumps(system) + ";")
    call = ('buildReport({run: RUN, runCount: 4, workflowName: "wan_comp_v12.json",'
            ' system: SYS, config: {sync_cuda: true, reset_peak: true}})')
    report = ctx.eval(call)

    print()
    for line in report.split("\n"):
        print("    | " + line)
    print()

    check("names the workflow", "wan_comp_v12.json" in report)
    check("reaches the OOM verdict",
          "DID NOT FINISH" in report and "OOM kill" in report)
    check("names the node it died in",
          "DIED IN" in report and "WanVideo Sampler" in report,
          "the suspect is the node that never completed, not the last that did")
    check("the suspect leads the report",
          report.index("WanVideo Sampler") < report.index("VHS_LoadVideo"))
    check("reports ceilings, not bare usage",
          "24.0 GB total" in report and "128.0 GB total" in report)
    check("flags the tight ceiling", "HEADROOM" in report)
    check("includes the trajectory", "TRAJECTORY" in report)
    check("separates peak from held",
          "TOP BY VRAM PEAK" in report and "STILL HELD AFTER RETURNING" in report,
          "different bugs, opposite fixes")
    check("includes launch flags with their values",
          "--reserve-vram 2" in report,
          "the value is the point; the bare flag name tells you nothing")
    check("includes the GPU", "RTX A5000" in report)
    check("counts cached nodes", "1 cached" in report)
    check("is small enough to paste", len(report) < 8000, f"{len(report)} chars")

    # A clean run must not cry wolf.
    clean = dict(run)
    clean["status"] = "ok"
    clean["ended"] = 1012.0
    clean["inflight"] = None
    ctx.eval("var CLEAN = " + json.dumps(clean) + ";")
    r2 = ctx.eval('buildReport({run: CLEAN, runCount: 1, workflowName: "x",'
                  ' system: SYS, config: {}})')
    check("clean run reports no death",
          "DID NOT FINISH" not in r2 and "DIED IN" not in r2
          and "Completed normally" in r2)

    # And an empty one must not throw.
    ctx.eval("var EMPTY = {prompt_id:'z', started:1, status:'ok',"
             " nodes:{}, samples:[], titles:{}};")
    r3 = ctx.eval('buildReport({run: EMPTY, runCount: 1, workflowName: "y",'
                  ' system: null, config: {}})')
    check("survives an empty run", isinstance(r3, str) and len(r3) > 0)

    # DynamicVRAM keeps weights outside the torch allocator: torch says 4 GB,
    # the card says 23 GB of 24. The headroom check must believe the card.
    dyn = dict(clean)
    dyn["samples"] = [dict(s, vram=4 * GB, res=5 * GB, dev=23 * GB, dev_total=24 * GB)
                      for s in samples]
    ctx.eval("var DYN = " + json.dumps(dyn) + ";")
    r4 = ctx.eval('buildReport({run: DYN, runCount: 1, workflowName: "d",'
                  ' system: SYS, config: {}})')
    check("headroom judged on the whole device, not torch's share",
          "HEADROOM" in r4 and "VRAM reached 95.8%" in r4 and "whole device peaked" in r4,
          r4[:400])

    # A failed run names the node and the exception.
    err = dict(clean)
    err["status"] = "error"
    err["error"] = {"node_id": "42", "class_type": "WanVideoSampler",
                    "exception_type": "torch.OutOfMemoryError",
                    "message": "CUDA out of memory. Tried to allocate 2.00 GiB\nmore"}
    ctx.eval("var ERR = " + json.dumps(err) + ";")
    r5 = ctx.eval('buildReport({run: ERR, runCount: 1, workflowName: "e",'
                  ' system: SYS, config: {}})')
    check("an errored run names the failing node and the exception",
          "ENDED IN ERROR" in r5 and "WanVideo Sampler (WanVideoSampler)" in r5
          and "torch.OutOfMemoryError: CUDA out of memory" in r5, r5[:500])


t_report()

# ─────────────────────────────────────────────────────────────────────
print("\n[7] chart grid maths")


def t_grid():
    """A grid is only an improvement if its lines land on numbers a human
    reads without thinking. Slice the real functions out of the panel
    (sliced, not copied — a copy would drift) and check the values."""
    try:
        import quickjs
    except Exception as e:
        check("quickjs available", False, f"{e!r}")
        return

    src = open(os.path.join(PACK, "web", "bat_profiler.js")).read()

    def slice_fn(name):
        marker = f"function {name}("
        i = src.index(marker)
        depth, j = 0, src.index("{", i)
        start = j
        while True:
            if src[j] == "{":
                depth += 1
            elif src[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        return src[i:j + 1]

    ctx = quickjs.Context()
    for fn in ("fmtBytes", "fmtTick", "niceTicks", "niceTimeStep", "shortTime"):
        ctx.eval(slice_fn(fn))

    GB = 1024 ** 3
    ctx.eval(f"var GB = {GB};")

    # The machine in the screenshot: 125 GB of RAM.
    ticks = json.loads(ctx.eval("JSON.stringify(niceTicks(125*GB))"))
    labels = json.loads(ctx.eval(
        "JSON.stringify(niceTicks(125*GB).map(function(v){return fmtTick(v)}))"))
    check("125 GB axis gets 4 gridlines", len(ticks) == 4, f"got {labels}")
    check("125 GB labels are round", labels == ["25 GB", "50 GB", "75 GB", "100 GB"],
          f"got {labels}")

    # The card in the screenshot: 24 GB.
    labels = json.loads(ctx.eval(
        "JSON.stringify(niceTicks(24*GB).map(function(v){return fmtTick(v)}))"))
    check("24 GB labels are round", labels == ["5 GB", "10 GB", "15 GB", "20 GB"],
          f"got {labels}")

    labels = json.loads(ctx.eval(
        "JSON.stringify(niceTicks(8*GB).map(function(v){return fmtTick(v)}))"))
    check("8 GB labels are round", labels == ["2 GB", "4 GB", "6 GB"], f"got {labels}")

    # A fitted axis on a small trace must not produce byte-level noise.
    labels = json.loads(ctx.eval(
        "JSON.stringify(niceTicks(288*1024*1024).map(function(v){return fmtTick(v)}))"))
    check("MB-scale axis stays readable",
          all(("MB" in l) for l in labels) and len(labels) >= 2, f"got {labels}")

    # Invariants that must hold for any ceiling.
    bad = []
    for gb in (1, 2, 6, 11, 12, 16, 24, 32, 40, 48, 64, 80, 96, 125, 128, 192, 256, 512):
        t = json.loads(ctx.eval(f"JSON.stringify(niceTicks({gb}*GB))"))
        if not t:
            bad.append(f"{gb}GB:none")
            continue
        if any(v >= gb * GB for v in t):
            bad.append(f"{gb}GB:over-top")
        gaps = {round(t[i + 1] - t[i]) for i in range(len(t) - 1)}
        if len(gaps) > 1:
            bad.append(f"{gb}GB:uneven")
        if not (2 <= len(t) <= 6):
            bad.append(f"{gb}GB:count={len(t)}")
    check("gridlines are even, inside the axis, 2-6 of them across every"
          " plausible ceiling", not bad, str(bad))

    noisy = []
    for gb in (1, 2, 6, 8, 12, 16, 24, 32, 48, 64, 96, 125, 128, 256):
        labs = json.loads(ctx.eval(
            f"JSON.stringify(niceTicks({gb}*GB).map(function(v){{return fmtTick(v)}}))"))
        noisy += [l for l in labs if l.endswith(".0 GB") or l.endswith(".0 MB")]
    check("no gridline label carries a pointless .0", not noisy, str(noisy[:6]))

    check("zero axis yields no grid",
          json.loads(ctx.eval("JSON.stringify(niceTicks(0))")) == [])

    # Time axis.
    for span, want in ((10, 2), (60, 15), (300, 60), (3600, 900)):
        got = ctx.eval(f"niceTimeStep({span})")
        check(f"time step for {span}s span",
              span / got <= 5 and 2 <= span / got <= 5 and got == want,
              f"got {got}, want {want}")

    check("short time under a minute", ctx.eval("shortTime(45)") == "45s")
    check("short time on the minute", ctx.eval("shortTime(60)") == "1m")
    check("short time with seconds", ctx.eval("shortTime(90)") == "1m30")
    check("short time over an hour", ctx.eval("shortTime(3660)") == "1h01")


t_grid()


def t_warn_once():
    """A probe fault is still swallowed (it may never fail a prompt) but is
    logged once per site, so an empty chart has an explanation."""
    print("\nprofiler faults are logged once")
    import logging

    class Grab(logging.Handler):
        def __init__(self):
            super().__init__()
            self.records = []

        def emit(self, record):
            self.records.append(record)

    h = Grab()
    prof.logger.addHandler(h)
    try:
        prof._WARNED.discard("a test site")
        for _ in range(3):
            try:
                raise RuntimeError("boom")
            except RuntimeError:
                prof._warn_once("a test site")
    finally:
        prof.logger.removeHandler(h)
    check("three faults at one site log one warning", len(h.records) == 1, str(len(h.records)))
    check("... with the traceback", bool(h.records and h.records[0].exc_info))


t_warn_once()

# ─────────────────────────────────────────────────────────────────────
print("\n" + ("FAILURES: " + ", ".join(failures) if failures else "All checks passed."))
sys.exit(1 if failures else 0)
