"""逐跳结论跨换表组合复用的单元/性质测试。

复用口径（与需求对应）：
- 同一保通要求 + 同一地址等价类，两个换表状态若只在“原校验未查表的设备”上
  有差异，结论（成功与失败均适用）直接复用；
- 查过表的设备换表后必须按当时最长前缀匹配重算；
- 每个请求最多保留 1024 条可复用结论，达上限淘汰并重算，结果仍正确；
- 无解证据的逐跳路径可用返回的换表状态与目的地址独立重放。
"""
from __future__ import annotations

import random

from app.ipcore import (
    RouteTableView,
    parse_prefix,
    simulate,
    simulate_trace,
)
from app.models import PlanRequest, Requirement, RouteTable
from app.planner import MAX_HOP_CONCLUSIONS, HopConclusionCache, solve


def _view_for(mask, devices, old, new, topo=None):
    tables = {
        d: (new[d] if mask & (1 << i) else old[d]) for i, d in enumerate(devices)
    }
    return RouteTableView(tables, topo)


def _parsed(tables_raw):
    return {
        d: {parse_prefix(p): nh for p, nh in rt.routes.items()}
        for d, rt in tables_raw.items()
    }


# ---------- 未查表设备上的差异：直接复用 ----------

def test_unconsulted_device_switch_is_reused():
    # 路径只经过 A（A 直送 ISP1），B 永不被查表；切 B 不应触发重算。
    old = {
        "A": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
        "B": RouteTable(routes={"10.0.0.0/16": "WRONG"}),
    }
    new = {
        "A": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
        "B": RouteTable(routes={"10.0.0.0/16": "WRONG2"}),
    }
    req = PlanRequest(
        old_tables=old,
        new_tables=new,
        requirements=[
            Requirement(entry_router="A", dst_prefix="10.0.0.0/16", exit_node="ISP1")
        ],
    )
    res = solve(req)
    assert res["status"] == "ok"
    stats = res["hop_conclusion_cache"]
    # 4 个换表状态都要校验，但只有 A 的两种换表情况会真正仿真（各 1 次），
    # 其余 2 次靠跨组合复用。
    assert stats["recomputed"] == 2
    assert stats["reuse_hits"] == 2
    assert stats["evictions"] == 0
    assert stats["stored"] <= MAX_HOP_CONCLUSIONS


def test_failure_verdict_is_reused_too():
    # B 旧表无 10/16 路由 => 状态 0 即 no_route 失败；只切 A 时路径与查表设备
    # 完全不变，失败结论必须复用。
    old = {
        "A": RouteTable(routes={"10.0.0.0/16": "B"}),
        "B": RouteTable(routes={}),
    }
    new = {
        "A": RouteTable(routes={"10.0.0.0/16": "B"}),
        "B": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
    }
    req = PlanRequest(
        old_tables=old,
        new_tables=new,
        requirements=[
            Requirement(entry_router="A", dst_prefix="10.0.0.0/16", exit_node="ISP1")
        ],
    )
    res = solve(req)
    assert res["status"] == "unsat"
    stats = res["hop_conclusion_cache"]
    # 两个不可行状态（只切 A / 都不切）共用同一条失败结论
    assert stats["reuse_hits"] >= 1
    assert res["witness"]["reason"] == "no_route"
    # 证据的查表设备集合正是路径上的 A、B
    assert set(res["witness"]["switched_devices"]) in (set(), {"A"})


# ---------- 查表设备换表：按当时 LPM 重算 ----------

def test_consulted_device_switch_forces_lpm_recompute():
    # A->B 路径；B 新表新增更长的 /24 前缀把流量改指 ISP2。
    # 复用旧结论会漏掉该违例，必须重算并落到 /24 等价类。
    old = {
        "A": RouteTable(routes={"0.0.0.0/0": "B"}),
        "B": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
    }
    new = {
        "A": RouteTable(routes={"0.0.0.0/0": "B"}),
        "B": RouteTable(routes={"10.0.0.0/16": "ISP1", "10.0.1.0/24": "ISP2"}),
    }
    req = PlanRequest(
        old_tables=old,
        new_tables=new,
        requirements=[
            Requirement(entry_router="A", dst_prefix="10.0.0.0/16", exit_node="ISP1")
        ],
    )
    res = solve(req)
    assert res["status"] == "unsat"
    w = res["witness"]
    assert w["dst_equivalence_class"] == "10.0.1.0/24"
    assert w["reason"] == "wrong_exit"
    # B 是被查表设备且发生换表 => 该等价类必然重算而非复用旧态结论
    stats = res["hop_conclusion_cache"]
    assert stats["recomputed"] >= 2
    # 命中的前缀必须体现最长前缀匹配（/24 而非 /16）
    matched = {h["matched_prefix"] for h in w["hop_by_hop"]}
    assert "10.0.1.0/24" in matched


def test_simulate_trace_reports_consulted_devices():
    old_p = _parsed(
        {
            "A": RouteTable(routes={"0.0.0.0/0": "B"}),
            "B": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
            "C": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
        }
    )
    view = RouteTableView(old_p, None)
    addr = parse_prefix("10.0.0.0/16")[0]
    result = simulate_trace(view, "A", addr, "ISP1")
    assert result.ok is True
    # C 不在路径上，绝不应被查表
    assert result.consulted == ["A", "B"]
    assert "C" not in result.consulted

    # 入口即出口的退化情形：不查表，结论与换表状态无关
    trivial = simulate_trace(view, "ISP1", addr, "ISP1")
    assert trivial.ok and trivial.consulted == []


# ---------- 容量上限与淘汰 ----------

def test_cap_1024_constant_and_eviction_keeps_correctness():
    assert MAX_HOP_CONCLUSIONS == 1024
    devices = [f"R{i}" for i in range(6)]
    old = {d: RouteTable(routes={"10.0.0.0/8": "ISP1"}) for d in devices}
    new = {}
    for i, d in enumerate(devices):
        nh = devices[i + 1] if i + 1 < len(devices) else "ISP1"
        new[d] = RouteTable(routes={"10.0.0.0/8": nh})
    req = PlanRequest(
        old_tables=old,
        new_tables=new,
        requirements=[
            Requirement(entry_router=devices[0], dst_prefix="10.0.0.0/8", exit_node="ISP1")
        ],
    )
    # 上限收紧到 2，制造大量淘汰；结论被淘汰后重算，计划仍须正确
    res = solve(req, hop_cache_limit=2)
    stats = res["hop_conclusion_cache"]
    assert res["status"] == "ok"
    assert stats["limit"] == 2
    assert stats["stored"] <= 2
    assert stats["evictions"] > 0
    # 独立复核返回计划的每个批次在全部内部顺序下都安全
    switched: set[str] = set()
    old_p, new_p = _parsed(old), _parsed(new)
    for batch in res["batches"]:
        devs = batch["devices"]
        for sub_mask in range(1 << len(devs)):
            sub = {devs[i] for i in range(len(devs)) if sub_mask & (1 << i)}
            state = switched | sub
            mask = sum(1 << i for i, d in enumerate(devices) if d in state)
            view = _view_for(mask, devices, old_p, new_p)
            ok, reason, _ = simulate(view, devices[0], parse_prefix("10.0.0.0/8")[0], "ISP1")
            assert ok, f"状态 {sorted(state)} 失败: {reason}"
        switched |= set(devs)


def test_cache_never_exceeds_limit_under_chain_load():
    devices = [f"R{i}" for i in range(8)]
    old = {d: RouteTable(routes={"10.0.0.0/8": "ISP1"}) for d in devices}
    new = {}
    for i, d in enumerate(devices):
        nh = devices[i + 1] if i + 1 < len(devices) else "ISP1"
        new[d] = RouteTable(routes={"10.0.0.0/8": nh})
    req = PlanRequest(
        old_tables=old,
        new_tables=new,
        requirements=[
            Requirement(entry_router=devices[0], dst_prefix="10.0.0.0/8", exit_node="ISP1")
        ],
    )
    for limit in (1, 3, 1024):
        res = solve(req, hop_cache_limit=limit)
        stats = res["hop_conclusion_cache"]
        assert stats["stored"] <= limit
        assert res["status"] == "ok"


# ---------- 性质：缓存结论恒等于现算结论 ----------

def test_reused_verdict_always_equals_fresh_simulation_randomized():
    """随机拓扑/表项下，缓存返回的每条结论都与独立现算逐跳结果完全一致。"""
    rng = random.Random(20261126)
    for _ in range(30):
        n = rng.randint(1, 6)
        devices = [f"R{i}" for i in range(n)]
        exits = [f"ISP{k}" for k in range(rng.randint(1, 3))]
        old, new = {}, {}
        for d in devices:
            def rand_table():
                t = {}
                for _ in range(rng.randint(0, 4)):
                    length = rng.randint(8, 30)
                    net = rng.randint(0, (1 << 32) - 1) & (0xFFFFFFFF << (32 - length)) & 0xFFFFFFFF
                    nh = rng.choice(devices + exits)
                    t[f"{'.'.join(str((net >> (8 * i)) & 0xFF) for i in (3, 2, 1, 0))}/{length}"] = nh
                return t
            old[d] = RouteTable(routes=rand_table())
            new[d] = RouteTable(routes=rand_table())
        entry = rng.choice(devices)
        exit_node = rng.choice(exits)
        req = PlanRequest(
            old_tables=old,
            new_tables=new,
            requirements=[
                Requirement(entry_router=entry, dst_prefix="10.0.0.0/8", exit_node=exit_node)
            ],
        )
        old_p, new_p = _parsed(old), _parsed(new)
        # 用极小上限强制淘汰路径也被覆盖
        res = solve(req, hop_cache_limit=rng.choice([1, 2, 4, 1024]))

        # 对全部 2^n 状态独立现算，比对可行性与逐跳记录
        from app.planner import _build_ecs, _build_tables, _validate_topology

        dev_list, o, nw = _build_tables(req)
        topo = _validate_topology(req, dev_list)
        ecs = _build_ecs(req.requirements, dev_list, o, nw)
        cache = HopConclusionCache(dev_list, o, nw, topo, limit=rng.choice([1, 3, 1024]))
        for mask in range(1 << n):
            view = _view_for(mask, dev_list, o, nw, topo)
            for ec_index, ec in enumerate(ecs):
                fresh = simulate_trace(view, ec.entry, ec.rep_addr, ec.exit_node)
                cached = cache.check(ec_index, ec, mask)
                assert cached.ok == fresh.ok
                assert cached.reason == fresh.reason
                assert [(h.node, h.matched_prefix, h.next_hop) for h in cached.hops] == [
                    (h.node, h.matched_prefix, h.next_hop) for h in fresh.hops
                ]
        assert cache.stored <= cache.limit
        assert res["status"] in ("ok", "unsat")


# ---------- 无解证据可独立重放 ----------

def test_unsat_witness_replays_with_returned_state_and_address():
    old = {
        "A": RouteTable(routes={"10.0.0.0/16": "B"}),
        "B": RouteTable(routes={"10.0.0.0/16": "ISP1"}),
    }
    new = {
        "A": RouteTable(routes={"10.0.0.0/16": "B"}),
        "B": RouteTable(routes={"10.0.0.0/16": "ISP2"}),
    }
    req = PlanRequest(
        old_tables=old,
        new_tables=new,
        requirements=[
            Requirement(entry_router="A", dst_prefix="10.0.0.0/16", exit_node="ISP1")
        ],
    )
    res = solve(req)
    assert res["status"] == "unsat"
    w = res["witness"]

    # 仅用返回的 switched_devices 与 dst_address 重建视图并重放
    state = set(w["switched_devices"])
    effective = {}
    for d in old:
        rt = new[d].routes if d in state else old[d].routes
        effective[d] = {parse_prefix(p): nh for p, nh in rt.items()}
    view = RouteTableView(effective, None)
    octets = [int(x) for x in w["dst_address"].split(".")]
    addr = sum(o << (8 * (3 - i)) for i, o in enumerate(octets))
    ok, reason, hops = simulate(view, w["entry_router"], addr, w["expected_exit"])
    assert not ok and reason == w["reason"]
    assert [h.node for h in hops] == [h["node"] for h in w["hop_by_hop"]]


def test_api_exposes_cache_limit_and_stats():
    from fastapi.testclient import TestClient

    from app.main import app

    client = TestClient(app)
    c = client.get("/constraints").json()
    assert c["max_hop_conclusions_per_request"] == MAX_HOP_CONCLUSIONS

    payload = {
        "old_tables": {
            "A": {"routes": {"10.0.0.0/16": "ISP1"}},
            "B": {"routes": {"10.0.0.0/16": "WRONG"}},
        },
        "new_tables": {
            "A": {"routes": {"10.0.0.0/16": "ISP1"}},
            "B": {"routes": {"10.0.0.0/16": "WRONG2"}},
        },
        "requirements": [
            {"entry_router": "A", "dst_prefix": "10.0.0.0/16", "exit_node": "ISP1"}
        ],
    }
    body = client.post("/plan", json=payload).json()
    stats = body["hop_conclusion_cache"]
    assert stats["limit"] == MAX_HOP_CONCLUSIONS
    assert stats["stored"] <= MAX_HOP_CONCLUSIONS
    assert stats["reuse_hits"] >= 1
    assert set(stats) == {"limit", "stored", "reuse_hits", "recomputed", "evictions"}
