"""Read-only semantic retrieval. In-memory indexes never extend or modify a source TTL."""
import atexit
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from functools import lru_cache, wraps
from itertools import combinations, islice
from pathlib import Path

import networkx as nx
from pyparsing import ParseResults
from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, URIRef, Variable, XSD
from rdflib.paths import Path as RdfPath, SequencePath
from rdflib.plugins.sparql import CUSTOM_EVALS
from rdflib.plugins.sparql.evaluate import evalBGP, evalPart
from rdflib.plugins.sparql.sparql import QueryContext
from rdflib.plugins.sparql.parser import parseQuery
from rdflib.plugins.sparql.parserutils import CompValue

from .config import DATA, SPARQL_WORKERS, ROOT, SOURCES, SPARQL_TIMEOUT

SCORING_SPARQL_TIMEOUT = max(25.0, SPARQL_TIMEOUT)

BRICK = Namespace("https://brickschema.org/schema/Brick#")
REF = Namespace("https://brickschema.org/schema/Brick/ref#")
VIEW = Path(os.getenv("IFC_RDF_VIEW") or DATA / "01_BIM/TLVL_BIM_support/TLVL_IFC_full_view.ttl")
if not VIEW.is_absolute():
    VIEW = ROOT / VIEW
VIEW_SHA = "a4e21d7c4c316ed798f136391ed7158523f3e6b49a0b6e3f7dd3f3df5ee16a3f"
# pyparsing's global SPARQL grammar is shared between concurrent workers.
PARSER_LOCK = threading.Lock()


def _building_cache(build):
    """Serialize cold starts per building. lru_cache alone can run concurrent misses twice."""
    cached = lru_cache(maxsize=None)(build)
    locks = {name: threading.Lock() for name in SOURCES}
    fallback = threading.Lock()

    @wraps(build)
    def get(building):
        with locks.get(building, fallback):
            return cached(building)

    get.cache_clear = cached.cache_clear
    get.cache_info = cached.cache_info
    return get


@_building_cache
def _ttl_source(building):
    path = DATA / "02_Semantic_Model" / SOURCES[building]
    raw = path.read_bytes()
    g = Graph().parse(data=raw, format="turtle", publicID=path.as_uri())
    return g, hashlib.sha256(raw).hexdigest()


@lru_cache
def graph(building):
    if building in ("ifc", "union"):
        if not view_ready():
            raise ValueError("缺少已校验的 Core24 IFC RDF 视图")
        if building == "ifc":
            return Graph().parse(VIEW, format="turtle")
        return graph("TLVL") + graph("ifc")
    return _ttl_source(building)[0]


def view_ready():
    return VIEW.is_file() and _view_hash(VIEW.stat().st_mtime_ns) == VIEW_SHA


@lru_cache
def _view_hash(mtime):
    with VIEW.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _inspect(node):
    if isinstance(node, CompValue):
        if node.name in ("ServiceGraphPattern", "DatasetClause"):
            raise ValueError("不允许远程 SERVICE 或 FROM 数据集")
        for child in node.values():
            _inspect(child)
    elif isinstance(node, (list, tuple, ParseResults)):
        for child in node:
            _inspect(child)


def connected_order(triples, bound=()):
    """Prefer joins on already bound variables before Cartesian products in any BGP."""
    remaining, bound, ordered = list(triples), set(bound), []
    def variables(t):
        return {x for x in t if isinstance(x, (Variable, BNode))}
    while remaining:
        t = min(
            remaining,
            key=lambda x: (
                len(variables(x) - bound),
                -len(variables(x) & bound),
                1 if isinstance(x[1], RdfPath) else 0,
            ),
        )
        bound.update(variables(t))
        ordered.append(t)
        remaining.remove(t)
    return ordered


def _reorder_algebra(node, bound=()):
    """Recursively reorder every BGP across UNION / OPTIONAL / Join / Distinct / Filter / subqueries."""
    if not isinstance(node, CompValue):
        return set(bound)
    name = node.name
    if name == "BGP":
        node["triples"] = connected_order(node.triples, bound)
        return set(bound) | {x for t in node.triples for x in t if isinstance(x, (Variable, BNode))}
    if name == "Union":
        v1 = _reorder_algebra(node.p1, bound)
        v2 = _reorder_algebra(node.p2, bound)
        return v1 | v2
    if name in ("LeftJoin", "Join", "Minus"):
        v1 = _reorder_algebra(node.p1, bound)
        p2_bound = v1 if name == "LeftJoin" or (name == "Join" and node.get("lazy")) else bound
        v2 = _reorder_algebra(node.p2, p2_bound)
        return v1 if name == "Minus" else (v1 | v2)
    cur = set(bound)
    for child in node.values():
        if isinstance(child, CompValue):
            cur = _reorder_algebra(child, cur)
    return cur


_EXEC_STATE = threading.local()


def _timeout_msg(timeout):
    return (f"SPARQL 查询超时（>{timeout:g}s）：可能存在笛卡尔积、冗余 UNION/OPTIONAL "
            "或过深属性路径，请精简查询并确保三元组通过共享变量直接连接。")


def _check_deadline():
    deadline = getattr(_EXEC_STATE, "deadline", None)
    if deadline is not None and time.monotonic() > deadline:
        raise TimeoutError(_timeout_msg(getattr(_EXEC_STATE, "timeout", SPARQL_TIMEOUT)))


def _optional_subselect(ctx, part):
    """Evaluate a subselect once in its own scope, retaining all outer bindings.

    RDFLib 7.1.4's correlated LeftJoin yields only the last subselect's projection,
    losing earlier columns and sometimes even the owner on missing groups.
    """
    inner = QueryContext(ctx.graph, initBindings=ctx.initBindings)
    inner.prologue = ctx.prologue
    right = list(evalPart(inner, part.p2))
    # Hash only keys bound in every right row. Sparse rows still need compatibility checks.
    keys = set(part.p1._vars or ())
    for row in right:
        keys.intersection_update(row)
    keys = tuple(keys)
    by_key = defaultdict(list)
    for row in right:
        by_key[tuple(row[k] for k in keys)].append(row)
    for left in evalPart(ctx, part.p1):
        _check_deadline()
        candidates = (by_key.get(tuple(left[k] for k in keys), ())
                      if all(k in left for k in keys) else right)
        found = False
        for row in candidates:
            if left.compatible(row):
                found = True
                yield left.merge(row)
        if not found:
            yield left


def _eval_bgp_connected(ctx, part):
    if not getattr(_EXEC_STATE, "active", False):
        raise NotImplementedError()
    _check_deadline()
    if (part.name == "LeftJoin" and part.expr.name == "TrueFilter"
            and part.p2.name == "ToMultiSet" and part.p2.p.name != "values"):
        return _optional_subselect(ctx, part)
    if part.name != "BGP":
        raise NotImplementedError()
    bound = {n for t in part.triples for n in t
             if isinstance(n, (Variable, BNode)) and ctx[n] is not None}
    return evalBGP(ctx, connected_order(part.triples, bound))


CUSTOM_EVALS["buildingagent_connected_bgp"] = _eval_bgp_connected


class _TimedGraph(Graph):
    """Zero-copy Graph view sharing store & namespaces with a cooperative per-query deadline."""
    def __init__(self, base, deadline, timeout):
        super().__init__(store=base.store, identifier=base.identifier, namespace_manager=base.namespace_manager)
        self._deadline = deadline
        self._timeout = timeout
        self._ticks = 0

    def triples(self, triple):
        self._ticks = (self._ticks + 1) & 255
        if not self._ticks and self._deadline is not None and time.monotonic() > self._deadline:
            raise TimeoutError(_timeout_msg(self._timeout))
        return super().triples(triple)


def _validate_sparql(building, sparql):
    if len(sparql) > 32000:
        raise ValueError("查询过长")
    if building in ("ifc", "union"):
        if not view_ready():
            raise ValueError("缺少已校验的 Core24 IFC RDF 视图")
    elif building not in SOURCES:
        raise KeyError(building)
    with PARSER_LOCK:
        parsed = parseQuery(sparql)
        if parsed[1].name not in ("SelectQuery", "AskQuery"):
            raise ValueError("仅允许本地 SELECT / ASK")
        _inspect(parsed)
    return parsed


def _execute_local(building, sparql, timeout=None):
    parsed = _validate_sparql(building, sparql)
    g = graph(building)
    with PARSER_LOCK:
        from rdflib.plugins.sparql.algebra import translateQuery
        query = translateQuery(parsed, initNs=dict(g.namespaces()))
    _reorder_algebra(query.algebra)
    deadline = (time.monotonic() + timeout) if timeout is not None else None
    target = _TimedGraph(g, deadline, timeout) if deadline is not None else g
    _EXEC_STATE.active = True
    _EXEC_STATE.deadline = deadline
    _EXEC_STATE.timeout = timeout or SPARQL_TIMEOUT
    try:
        result = target.query(query)
        if result.type == "ASK":
            return [{"ask": {"type": "literal", "value": str(bool(result)).lower()}}]
        variables = result.vars
        rows = []
        def binding(term):
            value = {"type": "uri" if isinstance(term, URIRef) else "bnode" if isinstance(term, BNode) else "literal",
                     "value": str(term)}
            if isinstance(term, Literal):
                if term.datatype:
                    value["datatype"] = str(term.datatype)
                if term.language:
                    value["xml:lang"] = term.language
            return value
        for i, row in enumerate(result.bindings):
            if (i & 255) == 0:
                _check_deadline()
            rows.append({str(key): binding(row[key]) for key in variables if key in row})
        return rows
    finally:
        _EXEC_STATE.active = False
        _EXEC_STATE.deadline = None


def _raise_worker_error(payload):
    kind, err = payload.get("kind"), payload.get("error") or "SPARQL 执行失败"
    if kind == "TimeoutError":
        raise TimeoutError(err)
    if kind == "ValueError":
        raise ValueError(err)
    raise RuntimeError(err)


class _SparqlWorker:
    """Persistent child process caching parsed TTLs and enforcing OS-level hard kill on timeout."""
    def __init__(self):
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "backend.semantic", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            cwd=str(ROOT),
            env=env,
        )
        self.queue = queue.Queue()
        self._reader = threading.Thread(target=self._pump, daemon=True)
        self._reader.start()

    def _pump(self):
        try:
            for line in self.proc.stdout:
                self.queue.put(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
            except (OSError, ValueError):
                pass
            self.queue.put(None)

    def alive(self):
        return self.proc.poll() is None

    def close(self):
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        if self.proc.poll() is None:
            try:
                self.proc.kill()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=2)
        except Exception:
            pass
        if self._reader.is_alive() and threading.current_thread() is not self._reader:
            self._reader.join(timeout=1.0)

    def run(self, building, sparql, timeout):
        req = json.dumps({"building": building, "sparql": sparql, "timeout": timeout}, ensure_ascii=False) + "\n"
        self.proc.stdin.write(req.encode("utf-8"))
        self.proc.stdin.flush()
        # Wait for graph(building) load/cache before starting the query execution timer.
        try:
            ack_raw = self.queue.get(timeout=max(30.0, timeout))
        except queue.Empty:
            self.close()
            raise TimeoutError(_timeout_msg(timeout))
        if ack_raw is None:
            self.close()
            raise RuntimeError("SPARQL 执行子进程异常退出")
        ack = json.loads(ack_raw.decode("utf-8"))
        if ack.get("stage") == "error":
            _raise_worker_error(ack)
        # Cooperative deadline fires at `timeout`; OS hard kill fires at `timeout + 1.0`.
        try:
            res_raw = self.queue.get(timeout=timeout + 1.0)
        except queue.Empty:
            self.close()
            raise TimeoutError(_timeout_msg(timeout))
        if res_raw is None:
            self.close()
            raise RuntimeError("SPARQL 执行子进程异常退出")
        res = json.loads(res_raw.decode("utf-8"))
        if not res.get("ok"):
            _raise_worker_error(res)
        return res["rows"]


_WORKER_POOL = queue.LifoQueue(maxsize=max(SPARQL_WORKERS, 4))
_LIVE_WORKERS = set()
_POOL_LOCK = threading.Lock()


def _checkout_worker():
    while True:
        try:
            w = _WORKER_POOL.get_nowait()
        except queue.Empty:
            w = _SparqlWorker()
            with _POOL_LOCK:
                _LIVE_WORKERS.add(w)
            return w
        if w.alive():
            return w
        w.close()
        with _POOL_LOCK:
            _LIVE_WORKERS.discard(w)


def _return_worker(w):
    if w.alive():
        try:
            _WORKER_POOL.put_nowait(w)
            return
        except queue.Full:
            pass
    w.close()
    with _POOL_LOCK:
        _LIVE_WORKERS.discard(w)


def _shutdown_workers():
    with _POOL_LOCK:
        workers = list(_LIVE_WORKERS)
        _LIVE_WORKERS.clear()
    for w in workers:
        w.close()


atexit.register(_shutdown_workers)


def execute(building, sparql, timeout=None):
    timeout = SPARQL_TIMEOUT if timeout is None else float(timeout)
    _validate_sparql(building, sparql)
    for attempt in range(2):
        worker = _checkout_worker()
        try:
            rows = worker.run(building, sparql, timeout)
            _return_worker(worker)
            return rows
        except TimeoutError:
            _return_worker(worker)
            raise
        except (BrokenPipeError, OSError):
            worker.close()
            with _POOL_LOCK:
                _LIVE_WORKERS.discard(worker)
            if attempt == 1:
                raise RuntimeError("SPARQL 执行子进程通信失败")
        except Exception:
            _return_worker(worker)
            raise


_ANCESTRIES = (RDFS.subClassOf * "*", RDFS.subClassOf * "+")
_TYPED_PATHS = (RDF.type, *(RDF.type / a for a in _ANCESTRIES))


def _extract_classes(triples):
    """Extract (path, class_uri) constraints per variable from direct and split rdf:type patterns."""
    supertypes = defaultdict(set)
    for s, p, o in triples:
        if p in _ANCESTRIES and isinstance(o, URIRef):
            supertypes[s].add((RDF.type / p, o))
    classes = defaultdict(set)
    for s, p, o in triples:
        if isinstance(o, URIRef) and p in _TYPED_PATHS:
            classes[s].add((p, o))
        elif p == RDF.type and isinstance(o, (Variable, BNode)):
            classes[s].update(supertypes[o])
    return classes


def _matching_subjects(g, var, cls_set, allowed, limit):
    """Yield up to limit distinct subjects in g matching every (path, class) constraint on var."""
    items = list(cls_set)
    if var in allowed:
        pool = allowed[var]
    else:
        p0, c0 = items[0]
        pool = g.subjects(p0, c0, unique=True)
    out = []
    for subj in pool:
        if all((subj, p, c) in g for p, c in items):
            out.append(subj)
            if len(out) >= limit:
                break
    return out


def _is_singleton_component(g, comp_vars, comp_triples, comp_classes, allowed, distinct, pv):
    """Return True if a disconnected component is proven to produce at most 1 row for 1 matched entity."""
    simple_pred = lambda p: isinstance(p, URIRef) or (
        isinstance(p, SequencePath) and all(isinstance(x, URIRef) for x in p.args)
    )
    for root, cls_set in comp_classes.items():
        found = _matching_subjects(g, root, cls_set, allowed, 2)
        if len(found) != 1:
            continue
        bound = {root: {found[0]}}
        unprojected_bnodes = set()
        remaining = [
            (s, p, o) for s, p, o in comp_triples
            if not (isinstance(o, URIRef) and (p in _TYPED_PATHS or p in _ANCESTRIES))
        ]
        ok = True
        progressed = True
        while progressed and ok:
            progressed = False
            for s, p, o in remaining:
                if s in bound and isinstance(o, (Variable, BNode)) and o not in bound:
                    if not simple_pred(p):
                        ok = False
                        break
                    vals = set()
                    for src in bound[s]:
                        for obj in g.objects(src, p, unique=True):
                            if o in allowed and obj not in allowed[o]:
                                continue
                            if o in comp_classes and not all((obj, cp, cc) in g for cp, cc in comp_classes[o]):
                                continue
                            vals.add(obj)
                            if len(vals) > 8:
                                break
                        if len(vals) > 8:
                            break
                    if len(vals) > 1:
                        if distinct and o not in pv and all(isinstance(v, BNode) for v in vals) and len(vals) <= 8:
                            unprojected_bnodes.add(o)
                        else:
                            ok = False
                            break
                    bound[o] = vals
                    progressed = True
                elif o in bound and isinstance(s, (Variable, BNode)) and s not in bound:
                    if not simple_pred(p):
                        ok = False
                        break
                    vals = set()
                    for tgt in bound[o]:
                        for subj in g.subjects(p, tgt, unique=True):
                            if s in allowed and subj not in allowed[s]:
                                continue
                            if s in comp_classes and not all((subj, cp, cc) in g for cp, cc in comp_classes[s]):
                                continue
                            vals.add(subj)
                            if len(vals) > 8:
                                break
                        if len(vals) > 8:
                            break
                    if len(vals) > 1:
                        ok = False
                        break
                    bound[s] = vals
                    progressed = True
        if ok and comp_vars <= set(bound):
            if all(len(bound[v]) <= 1 for v in comp_vars if v not in unprojected_bnodes):
                return True
    return False


def _singleton_colisting_ok(g, comp_vars, triples, allowed, distinct, pv):
    """Allow two independent typed listings when both are populated and at least one is a 1-row singleton."""
    if len(comp_vars) != 2:
        return False
    singletons = 0
    for cv in comp_vars:
        ctriples = [t for t in triples if any(x in cv for x in t)]
        cclasses = _extract_classes(ctriples)
        if not cclasses:
            return False
        if not all(_matching_subjects(g, v, cs, allowed, 1) for v, cs in cclasses.items()):
            return False
        if _is_singleton_component(g, cv, ctriples, cclasses, allowed, distinct, pv):
            singletons += 1
    return singletons >= 1


def _multivalue_issue(g, triples, constrained, allowed, mandatory, projected):
    """Look for independent sibling fields with multiple values on the SAME actual owner."""
    branches = defaultdict(list)
    classes = _extract_classes(mandatory)
    # A split type variable ranges only over types satisfying its ancestry path.
    ancestry = defaultdict(set)
    for s, p, o in mandatory:
        if p in _ANCESTRIES and isinstance(o, URIRef):
            ancestry[s].add((p, o))
    for s, p, o in triples:
        if not isinstance(o, (Variable, BNode)) or o in constrained:
            continue
        if isinstance(p, URIRef) or (isinstance(p, SequencePath) and all(isinstance(x, URIRef) for x in p.args)):
            branches[s].append((p, o))

    def matches(v, role):
        return ((role not in allowed or v in allowed[role])
                and all((v, p, c) in g for p, c in classes[role])
                and all((v, p, c) in g for p, c in ancestry[role]))

    def multiple(owner, subject, path, role):
        # A single reference can itself carry many values. Follow the queried
        # branch only, stopping as soon as two targets are observed.
        pending = [(subject, path, role)]
        seen = {owner}
        while pending:
            current, predicate, target = pending.pop()
            if target in seen:
                continue
            seen.add(target)
            values = (v for v in g.objects(current, predicate, unique=True) if matches(v, target))
            found = list(islice(values, 2))
            if len(found) == 2:
                return True
            if found:
                pending.extend((found[0], p, o) for p, o in branches.get(target, ()))
        return False

    for owner, fields in branches.items():
        if len(fields) < 2:
            continue
        # A path linking the two roles independently of the owner constrains their pairing.
        links = nx.Graph()
        for s, _, o in triples:
            if owner not in (s, o) and isinstance(o, (Variable, BNode)):
                links.add_edge(s, o)
        for (left, a), (right, b) in combinations(fields, 2):
            if a == b or (a in links and b in links and nx.has_path(links, a, b)):
                continue
            # Only mandatory, projected entity roles define a joint row.
            # Optional decorations and hidden witnesses do not define pairs.
            joint = ({a, b} <= projected and (owner, left, a) in mandatory
                     and (owner, right, b) in mandatory and classes[a] and classes[b]
                     and {c for _, c in classes[a]} != {c for _, c in classes[b]}
                     and left == right and left != RDF.type)
            start = left.args[0] if isinstance(left, SequencePath) else left
            if isinstance(owner, URIRef):
                candidates = [owner]
            elif owner in allowed:
                candidates = allowed[owner]
            else:
                candidates = g.subjects(start, None, unique=True)
            for subject in candidates:
                if (matches(subject, owner) and multiple(owner, subject, left, a)
                        and multiple(owner, subject, right, b)):
                    if joint:
                        # Exempt only the role bindings themselves. Repeating
                        # descendants still multiply each individual pair.
                        def decorated(path, role):
                            return any(multiple(role, entity, p, child)
                                       for entity in g.objects(subject, path, unique=True)
                                       if matches(entity, role)
                                       for p, child in branches.get(role, ()) if child != owner)
                        if not decorated(left, a) and not decorated(right, b):
                            continue
                    return (f"Multi-valued branches {a.n3()} and {b.n3()} on {owner.n3()} can form a Cartesian "
                            "product. Preserve the owner and raw entity bindings. Use a shared record for "
                            "paired fields. For requested pairs bind both typed roles mandatorily and project both URIs. "
                            "For existence only use FILTER EXISTS. Omit repeating "
                            "decorations. Do not aggregate identifiers into strings.")
    return None


def _join_issue(g, node):
    """Check joins within a scope. UNION alternatives and subqueries have separate row sets."""
    triples, constrained, connections, allowed = [], set(), [], {}
    expressions = []
    distinct = False
    pv = set()

    def variables(expr):
        if isinstance(expr, Variable):
            yield expr
        elif isinstance(expr, CompValue):
            for child in expr.values():
                yield from variables(child)
        elif isinstance(expr, (list, tuple)):
            for child in expr:
                yield from variables(child)

    mandatory = set()

    def walk(part, required=True):
        nonlocal distinct
        if part.name == "BGP":
            triples.extend(part.triples)
            if required:
                mandatory.update(part.triples)
        elif part.name == "Union":
            connections.append(part["_vars"])
            return _join_issue(g, part.p1) or _join_issue(g, part.p2)
        elif part.name == "ToMultiSet":
            if part.p.name == "values":
                for key in part.p.res[0] if part.p.res else ():
                    values = {row[key] for row in part.p.res}
                    if "UNDEF" not in values:
                        allowed[key] = values
                if len(part.p.res) > 1:
                    connections.append(set(part.p.res[0]))
            else:
                project = part.p
                while "PV" not in project and "p" in project:
                    project = project.p
                connections.append(project["PV"] if "PV" in project else part["_vars"])
                return _join_issue(g, part.p)
        elif part.name in ("Join", "LeftJoin"):
            if part.name == "LeftJoin":
                if keys := set(variables(part.expr)):
                    expressions.append(keys)
            return walk(part.p1, required) or walk(part.p2, required and part.name == "Join")
        elif part.name == "Minus":
            return walk(part.p1, required)
        elif "p" in part:
            if part.name == "Distinct":
                distinct = True
            if "PV" in part:
                pv.update(part["PV"])
            if part.name in ("Filter", "Extend"):
                keys = set(variables(part.expr))
                if part.name == "Filter":
                    # A text/range filter is not a uniqueness constraint.
                    expr = part.expr
                    if (isinstance(expr, CompValue) and expr.name == "RelationalExpression"
                            and expr.op == "=" and isinstance(expr.other, URIRef)
                            and isinstance(expr.expr, Variable) and required):
                        constrained.add(expr.expr)
                else:
                    keys.add(part.var)
                expressions.append(keys)
            return walk(part.p, required)
        return None

    issue = walk(node)
    if issue:
        return issue
    # Include fixed subjects, since two fields on the same named owner share a key.
    for s, p, o in triples:
        connections.append({s} | {v for v in (p, o) if isinstance(v, (Variable, BNode))})
    # Aliases, aggregates and filters can connect bindings but cannot create rows.
    sources = set().union(*connections)
    joined = nx.Graph()
    for group in connections + expressions:
        if group:
            joined.add_nodes_from(group)
            nx.add_path(joined, list(group))
    comp_vars = [{v for v in group & sources if isinstance(v, Variable)}
                 for group in nx.connected_components(joined)]
    comp_vars = [cv for cv in comp_vars if cv]
    groups = [sorted(v.n3() for v in cv) for cv in comp_vars]
    # For two independent class listings (optionally decorated with single-valued
    # attributes), a proven 1-row singleton component cannot multiply the other list.
    if len(comp_vars) == 2 and not expressions and _singleton_colisting_ok(
            g, comp_vars, triples, allowed, distinct, pv):
        return _multivalue_issue(g, triples, constrained, allowed, mandatory, pv)
    if len(groups) > 1:
        names = " x ".join("{" + ", ".join(group) + "}" for group in groups[:4])
        return (f"Disconnected groups {names} form a Cartesian product. Join related entities with "
                "observed links. For independent lists bind one entity and its type with a class filter.")
    return _multivalue_issue(g, triples, constrained, allowed, mandatory, pv)


def _select_algebra(building, sparql, *, explicit=False):
    parsed = _validate_sparql(building, sparql)
    if explicit and (parsed[1].name != "SelectQuery" or "projection" not in parsed[1]):
        raise ValueError("Use an explicit SELECT with core entities and question-relevant fields.")
    g = graph(building)
    with PARSER_LOCK:
        from rdflib.plugins.sparql.algebra import translateQuery
        return translateQuery(parsed, initNs=dict(g.namespaces())).algebra


def projected_vars(building, sparql):
    algebra = _select_algebra(building, sparql)
    return [str(v) for v in algebra.PV] if algebra.name == "SelectQuery" else []


def diagnose_cartesian_query(building, sparql, *, algebra=None):
    if algebra is None:
        try:
            algebra = _select_algebra(building, sparql)
        except Exception:
            return None
    timed = _TimedGraph(graph(building), time.monotonic() + SPARQL_TIMEOUT, SPARQL_TIMEOUT)
    return _join_issue(timed, algebra)


def semantic_columns(building, sparql):
    """Validate generated SELECTs before execution. Never trim, reorder or rewrite their columns."""
    algebra = _select_algebra(building, sparql, explicit=True)
    if problem := diagnose_cartesian_query(building, sparql, algebra=algebra):
        raise ValueError(problem)
    return [str(var) for var in algebra.PV]


def flatten(rows):
    return [{k: v["value"] for k, v in row.items()} for row in rows]


def local(term):
    return re.split(r"[/#]", str(term))[-1]


def lex(text):
    aliases = {"冷机":" chiller ", "冷水机":" chiller ", "水泵":" pump ", "电压":" voltage ",
               "电流":" current ", "流量":" flow ", "测点":" point ", "温度":" temperature ",
               "楼层":" storey ", "屋顶":" roof ", "供给":" feeds ", "功率":" power ", "传感器":" sensor "}
    for src, dest in aliases.items():
        text = text.replace(src, dest)
    text = re.sub(r"\btime[\s_-]+series\b", " timeseries ", text, flags=re.I)
    text = re.sub(r"\bdata[\s_-]+(?:streams?|series)\b", " timeseries ", text, flags=re.I)
    text = re.sub("([a-z])([A-Z])", r"\1 \2", text).lower()
    norm = {"temp": "temperature", "electricity": "electric", "electrical": "electric", "outdoor": "outside"}
    words = [norm.get(w, w) for w in re.findall(r"[a-z]+|\d+", text)]
    return [w[:-1] if len(w)>4 and w.endswith("s") and w != "status" else w for w in words]


_META_NS = (
    "http://www.w3.org/2002/07/owl#",
    "http://www.w3.org/ns/shacl#",
    "http://www.w3.org/2000/01/rdf-schema#",
    "http://www.w3.org/1999/02/22-rdf-syntax-ns#",
)
_SCHEMA_DEF_NS = (
    *_META_NS,
    "https://brickschema.org/schema/Brick#",
    "https://brickschema.org/schema/BrickTag#",
    "https://brickschema.org/schema/BrickShape#",
    "https://w3id.org/rec",
    "http://qudt.org/",
    "https://schema.org/",
)


def tokens(text):
    words = lex(text)
    return Counter(words + [a+"_"+b for a,b in zip(words,words[1:])])


class Index:
    """Sparse TF-IDF cosine vectors over graph terms plus a directed, labelled adjacency index."""
    def __init__(self, building):
        g = self.g = graph(building)
        self.links = nx.MultiGraph()
        self.classes = (set(g.objects(None, RDF.type))
                        | set(g.objects(None, RDFS.subClassOf))
                        | set(g.subjects(RDFS.subClassOf, None)))
        self.props = set(g.predicates())
        self.blank_labels = {}
        subjects = {s for s in g.subjects() if isinstance(s, URIRef)}
        self.names = {}
        terms = self.classes | self.props | subjects
        for t in sorted(terms, key=str):
            if isinstance(t, URIRef):
                self.names[t] = t.n3(g.namespace_manager)
        self.docs = {t: tokens(local(t)) for t in self.names}
        freq = Counter(w for c in self.docs.values() for w in c)
        self.idf = {w: math.log((len(self.docs)+1)/(n+1))+1 for w,n in freq.items()}
        self.postings = defaultdict(list)
        for t, c in self.docs.items():
            for w, x in self.vector(c).items():
                self.postings[w].append((t, x))
        self.node_types = defaultdict(set)
        for s, _, c in g.triples((None, RDF.type, None)):
            if isinstance(s, URIRef) and isinstance(c, URIRef):
                self.node_types[s].add(c)
        self.meta_types = {c for c in self.classes
                           if isinstance(c, URIRef) and (str(c).startswith(_META_NS)
                                                         or str(c).endswith(("#Tag", "#Class", "#EntityProperty")))}
        self.data_entities = {
            s for s, types in self.node_types.items()
            if s not in self.classes and s not in self.props
            and not (types <= self.meta_types)
            and not str(s).startswith(_SCHEMA_DEF_NS)
        }
        self.direct_counts = Counter()
        for s in self.data_entities:
            for c in self.node_types[s]:
                if c not in self.meta_types:
                    self.direct_counts[c] += 1
        self.inst_subclasses = defaultdict(list)
        for sub, cnt in self.direct_counts.items():
            if cnt <= 0:
                continue
            for sup in g.transitive_objects(sub, RDFS.subClassOf):
                if sup != sub and isinstance(sup, URIRef) and sup not in self.meta_types:
                    self.inst_subclasses[sup].append(sub)
        for sup, subs in self.inst_subclasses.items():
            subs.sort(key=lambda c: (-self.direct_counts[c], self.fmt(c)))
        self.instantiated_classes = {
            c for c in self.classes
            if isinstance(c, URIRef) and (self.direct_counts[c] > 0 or self.inst_subclasses[c])
        }
        self.ontology_classes = {
            c for c in self.classes
            if isinstance(c, URIRef)
            and (any(o != c for o in g.objects(c, RDFS.subClassOf))
                 or any(s != c for s in g.subjects(RDFS.subClassOf, c)))
        }
        self.class_edges = defaultdict(set)
        self.class_edge_counts = Counter()
        schema_edge_ns = (
            "http://www.w3.org/ns/shacl#",
            "http://www.w3.org/2002/07/owl#",
            "http://www.w3.org/2004/02/skos/core#",
        )
        for s,p,o in sorted(g, key=lambda triple: tuple(map(str, triple))):
            if isinstance(o, Literal) or p == RDF.type:
                continue
            if isinstance(o, BNode) and o not in self.blank_labels:
                self.blank_labels[o] = f"_:b{len(self.blank_labels)}"
            if p == RDFS.subClassOf or str(p).startswith(schema_edge_ns):
                continue
            if not self.data_entities or s in self.data_entities or o in self.data_entities:
                self.links.add_edge(s,o, triple=(s,p,o))
            if s in self.data_entities and o in self.data_entities:
                for sc in self.node_types[s] - self.meta_types:
                    for oc in self.node_types[o] - self.meta_types:
                        edge = (sc, p, oc)
                        self.class_edges[sc].add(edge)
                        self.class_edges[oc].add(edge)
                        self.class_edge_counts[edge] += 1

    def vector(self, counts):
        weights = {w: self.idf[w] * (1+math.log(n)) for w,n in counts.items() if w in self.idf}
        norm = math.sqrt(sum(x*x for x in weights.values())) or 1
        return {w: x/norm for w,x in weights.items()}

    def literal_matches(self, text):
        """Resolve explicit labels in the question via RDF object lookups, without a field index."""
        hits = set()
        for word in set(re.findall(r"\w+(?:[.:/-]\w+)*", text)):
            for value in {word, word.upper(), word.lower()}:
                for obj in (Literal(value), Literal(value, datatype=XSD.string)):
                    for subject in self.g.subjects(None, obj):
                        if subject in self.data_entities:
                            hits.add(subject)
                        elif isinstance(subject, BNode):
                            hits.update(s for s in self.g.subjects(None, subject) if s in self.data_entities)
        return hits

    def rank(self, text):
        scores = Counter()
        for w,x in self.vector(tokens(text)).items():
            for t,y in self.postings[w]:
                scores[t] += x*y
        return sorted(
            scores.items(),
            key=lambda kv: (
                -round(kv[1], 6),
                0 if kv[0] in self.ontology_classes else 1,
                0 if str(kv[0]).startswith(str(BRICK)) else 1,
                self.fmt(kv[0]),
            ),
        )

    def fmt(self, t):
        if isinstance(t, BNode):
            return self.blank_labels.get(t, t.n3())
        if t in self.names:
            return self.names[t]
        return t.n3(self.g.namespace_manager)[:200]

    def line(self, triple):
        return " ".join(self.fmt(t) for t in triple)

    def primary_class(self, node):
        types = self.node_types.get(node, set()) - self.meta_types
        if not types:
            return None
        return min(types, key=lambda c: (not str(c).startswith(str(BRICK)), self.fmt(c)))

    def _examples(self, triple):
        """Show a matched edge and, if available, local literal edges one hop beyond it."""
        _, p, o = triple
        edge = self.line(triple)
        if p == RDF.type or isinstance(o, Literal) or o in self.classes:
            return [edge]
        values = sorted((self.line((o, k, v)) for k, v in self.g.predicate_objects(o)
                         if isinstance(v, Literal)))
        return [f"{edge} . {line}" for line in values[:4]] or [edge]

    def _neighborhood(self, node):
        # Pick one neighbor per outgoing relation before sampling repeated edges.
        by_predicate = {}
        for p, o in sorted(self.g.predicate_objects(node), key=lambda pair: tuple(map(str, pair))):
            if p != RDF.type:
                by_predicate.setdefault(p, o)
        samples = [self._examples((node, p, o)) for p, o in by_predicate.items()]
        lines = [group[0] for group in samples]
        lines.extend(line for group in samples for line in group[1:])
        incoming = sorted(self.line(tr) for tr in self.g.triples((None, None, node)))
        return (lines + incoming[:3])[:8]

    def context(self, t):
        g = self.g
        if t in self.props:
            examples = []
            for triple in islice(g.triples((None, t, None)), 20):
                s, _, value = triple
                if isinstance(value, Literal):
                    parent = next(g.triples((None, None, s)), None)
                    if parent:
                        examples.append(f"{self.line(parent)} . {self.line(triple)}")
                        continue
                examples.extend(self._examples(triple))
            return list(dict.fromkeys(examples))[:8]
        elif t in self.classes:
            insts = sorted((s for s in g.subjects(RDF.type, t) if s in self.data_entities), key=str)
            if not insts:
                insts = sorted(g.subjects(RDF.type, t), key=str)
            out = [self.line((s, RDF.type, t)) for s in insts[:2]]
            out.extend(sorted(self.line(row) for row in g.triples((t, RDFS.subClassOf, None)))[:3])
            # For abstract superclasses with 0 direct instances, surface instantiated subclasses and sample instances.
            if not insts and self.inst_subclasses.get(t):
                for sub in self.inst_subclasses[t][:4]:
                    out.append(f"{self.fmt(sub)} rdfs:subClassOf* {self.fmt(t)}")
                for sub in self.inst_subclasses[t][:2]:
                    sub_inst = next((s for s in sorted(g.subjects(RDF.type, sub), key=str) if s in self.data_entities), None)
                    if sub_inst is not None:
                        out.append(self.line((sub_inst, RDF.type, sub)))
            # Expand only a representative of the retrieved class. The same
            # edge and literal traversal applies to every vocabulary and graph.
            if insts:
                out.extend(self._neighborhood(insts[0]))
            return list(dict.fromkeys(out))[:8]
        types = sorted(self.line(row) for row in g.triples((t, RDF.type, None)))
        return (types[:2] + self._neighborhood(t))[:8]


@_building_cache
def index(building):
    return Index(building)


def vg_rag_tool(building, text, k=5):
    idx = index(building)
    ranked = idx.rank(text)
    groups = {"classes": [], "entities": [], "properties": []}
    fallback_classes = []
    # Literal equality is a separate signal, not a cosine score.
    exact = idx.literal_matches(text)
    for node in sorted(exact, key=idx.fmt)[:k]:
        groups["entities"].append({"term": idx.fmt(node), "literal_match": True, "triples": idx.context(node)})

    def class_item(node, score):
        item = {"term": idx.fmt(node), "cosine": round(score, 5), "triples": idx.context(node)}
        direct = idx.direct_counts.get(node, 0)
        subs = idx.inst_subclasses.get(node, [])
        if direct or subs:
            item["direct_instances"] = direct
        if subs:
            item["subclass_instances"] = sum(idx.direct_counts[s] for s in subs)
            item["instantiated_subclasses"] = [idx.fmt(s) for s in subs[:6]]
        return item

    for node, score in ranked:
        if node in idx.classes:
            if node in idx.instantiated_classes:
                if len(groups["classes"]) < k:
                    groups["classes"].append(class_item(node, score))
            elif len(fallback_classes) < k and node not in idx.meta_types:
                fallback_classes.append((node, score))
        elif node in idx.props:
            if len(groups["properties"]) < k:
                groups["properties"].append({"term": idx.fmt(node), "cosine": round(score, 5), "triples": idx.context(node)})
        elif node in idx.data_entities or not idx.data_entities:
            if node not in exact and len(groups["entities"]) < k:
                groups["entities"].append({"term": idx.fmt(node), "cosine": round(score, 5), "triples": idx.context(node)})
    for node, score in fallback_classes:
        if len(groups["classes"]) >= k:
            break
        groups["classes"].append(class_item(node, score))
    return groups


def diagnose_empty_query(building, sparql):
    """Inspect a 0-row SPARQL query against the local RDF graph to emit factual retry hints."""
    try:
        parsed = _validate_sparql(building, sparql)
        g = graph(building)
        idx = index(building)
        with PARSER_LOCK:
            from rdflib.plugins.sparql.algebra import translateQuery
            query = translateQuery(parsed, initNs=dict(g.namespaces()))
    except Exception:
        return None
    hints = []
    seen = set()

    def add(msg):
        if msg not in seen:
            seen.add(msg)
            hints.append(msg)

    graph_ns = {p: str(ns) for p, ns in g.namespaces()}
    for decl in parsed[0]:
        if isinstance(decl, CompValue) and decl.name == "PrefixDecl":
            prefix = str(decl.get("prefix") or "")
            iri = str(decl.get("iri") or "")
            expected = graph_ns.get(prefix)
            if expected and iri != expected:
                add(f"Prefix {prefix}: is declared as <{iri}>, but this graph binds {prefix}: to <{expected}>.")

    def walk(node):
        if not isinstance(node, CompValue):
            return
        if node.name == "BGP":
            for s, p, o in node.triples:
                is_type_path = isinstance(p, SequencePath) and bool(p.args) and p.args[0] == RDF.type
                if (p == RDF.type or is_type_path) and isinstance(o, URIRef):
                    direct = idx.direct_counts.get(o, 0)
                    subs = idx.inst_subclasses.get(o, [])
                    if p == RDF.type and direct == 0 and subs:
                        total = sum(idx.direct_counts[c] for c in subs)
                        sample = ", ".join(idx.fmt(c) for c in subs[:4])
                        add(f"Class {idx.fmt(o)} has 0 direct rdf:type instances but {total} subclass instances "
                            f"({sample}); use rdf:type/rdfs:subClassOf* {idx.fmt(o)} instead of bare rdf:type.")
                    elif direct == 0 and not subs:
                        add(f"Class {idx.fmt(o)} has 0 instances in this graph; choose an instantiated class from the retrieved graph context or leave the subject untyped.")
                elif isinstance(p, URIRef) and p != RDF.type:
                    if p not in idx.props:
                        add(f"Predicate {idx.fmt(p)} does not exist in this graph; check prefix IRIs and retrieved predicates.")
                    else:
                        if isinstance(s, URIRef) and s in idx.data_entities and not any(g.triples((s, p, None))):
                            add(f"Entity {idx.fmt(s)} has no outgoing {idx.fmt(p)} triples in this graph; "
                                "remove unverified containment or hardcoded example URIs.")
                        if isinstance(o, URIRef) and o in idx.data_entities and not any(g.triples((None, p, o))):
                            add(f"Entity {idx.fmt(o)} has no incoming {idx.fmt(p)} triples in this graph; "
                                "remove unverified containment or hardcoded example URIs.")
        for child in node.values():
            if isinstance(child, CompValue):
                walk(child)

    walk(query.algebra)
    return " ".join(hints[:4]) if hints else None


def class_relations_tool(building, class_terms, limit=24):
    idx = index(building)
    by_name = {name: uri for uri, name in idx.names.items() if uri in idx.classes}
    raw_seeds = {by_name[t] for t in class_terms if t in by_name}
    seeds = set(raw_seeds)
    for c in raw_seeds:
        seeds.update(idx.inst_subclasses.get(c, ()))
    direct, neighbors = set(), set()
    for c in seeds:
        for e in idx.class_edges.get(c, ()):
            direct.add(e)
            neighbors.add(e[0])
            neighbors.add(e[2])
    if not direct:
        ranked = sorted(
            idx.class_edge_counts.items(),
            key=lambda kv: (-kv[1], not (str(kv[0][1]).startswith(str(BRICK)) or str(kv[0][1]).startswith(str(REF))), idx.line(kv[0])),
        )
        return [idx.line(e) for e, _ in ranked[:limit]]
    bridge = {e for c in neighbors - seeds for e in idx.class_edges.get(c, ())
              if e[0] in neighbors and e[2] in neighbors and e not in direct}
    def rank_edge(e):
        line = idx.line(e)
        return (e not in direct, -idx.class_edge_counts.get(e, 0),
                not (str(e[1]).startswith(str(BRICK)) or str(e[1]).startswith(str(REF))), line)
    return [idx.line(e) for e in sorted(direct | bridge, key=rank_edge)][:limit]


def path_based_rag_tool(building, endpoints, question, cutoff=8, max_paths=3):
    idx = index(building)

    def instances(cls):
        found = {s for s in idx.g.subjects(RDF.type, cls) if s in idx.data_entities}
        for sub in idx.inst_subclasses.get(cls, ()):
            found.update(s for s in idx.g.subjects(RDF.type, sub) if s in idx.data_entities)
        if not found:
            found = set(idx.g.subjects(RDF.type, cls))
            if not found:
                for sub in idx.g.transitive_subjects(RDFS.subClassOf, cls):
                    found.update(idx.g.subjects(RDF.type, sub))
        return sorted(found, key=str)

    # Resolve an endpoint to instantiated graph nodes (preferring instantiated classes & data entities).
    def resolve(key):
        exact = sorted(idx.literal_matches(key), key=idx.fmt)
        if exact:
            return exact[:8], exact[0], None
        hits = idx.rank(key)
        if not hits:
            return [], None, None
        prop_top = hits[0][0] if hits[0][0] in idx.props else None
        node_hits = [(n, score) for n, score in hits
                     if n not in idx.props and (n in idx.instantiated_classes or n in idx.data_entities)]
        if not node_hits:
            node_hits = [(n, score) for n, score in hits if n not in idx.props]
        if node_hits:
            t, top = node_hits[0]
            if t in idx.classes:
                return instances(t), t, prop_top
            return [n for n, score in node_hits if score == top][:8], t, prop_top
        return [], None, prop_top

    def prop_owners(prop):
        nodes = set()
        for s in idx.g.subjects(prop, None):
            if isinstance(s, BNode):
                nodes.update(idx.g.subjects(None, s))
            elif s in idx.links:
                nodes.add(s)
        return sorted(nodes, key=str)

    # Question-guided graph path re-ranking. Count each matched unigram
    # or bigram once, even when the same class occurs on adjacent edges.
    question_weights = idx.vector(tokens(question or ""))

    def relevance(triples):
        terms = {p for _, p, _ in triples}
        terms.update(idx.primary_class(n) or n for s, _, o in triples for n in (s, o))
        matched = {w for term in terms for w in idx.docs.get(term, ()) if w in question_weights}
        return math.fsum(question_weights[w] for w in matched)

    def abstract_edge(triple):
        s, p, o = triple
        sc = idx.primary_class(s)
        oc = idx.primary_class(o)
        return f"{idx.fmt(sc) if sc else idx.fmt(s)} {idx.fmt(p)} {idx.fmt(oc) if oc else idx.fmt(o)}"

    def search(left, right):
        starts = sorted(set(left) & set(idx.links), key=str)
        targets = set(right) & set(idx.links)
        if not starts or not targets or set(starts) == targets:
            return [], []
        # Run multi-source BFS from the smaller set so every distinct target subtype is represented.
        if len(starts) > len(targets):
            starts, targets = sorted(targets, key=str), set(starts)
        paths = nx.multi_source_dijkstra_path(idx.links, starts, cutoff=cutoff, weight=None)
        choices = sorted((p for t, p in paths.items() if t in targets and len(p) > 1),
                         key=lambda p: (len(p), str(p[-1])))
        if not choices:
            return [], []
        # Keep the existing shortest-path pool, but rank before the context limits.
        min_len = len(choices[0])
        shortest = [p for p in choices if len(p) == min_len]
        ranks = Counter()
        candidates, overflow, seen_templates = [], [], set()
        for p in shortest:
            triples = [next(iter(idx.links[a][b].values()))["triple"] for a, b in zip(p, p[1:])]
            ex_edges = [idx.line(tr) for tr in triples]
            cls_edges = [abstract_edge(tr) for tr in triples]
            sig = tuple(cls_edges)
            entry = {
                "nodes": [idx.fmt(n) for n in p],
                "class_edges": cls_edges,
                "example_edges": ex_edges,
                "edges": ex_edges,
            }
            if sig not in seen_templates:
                seen_templates.add(sig)
                mid = tuple(idx.fmt(idx.primary_class(n) or n) for n in p[1:-1]) if len(p) > 2 else sig
                # Resolve ties by the original round-robin order across intermediates.
                candidates.append((-relevance(triples), ranks[mid], mid, entry))
                ranks[mid] += 1
            elif len(overflow) < max_paths:
                overflow.append(entry)
        candidates.sort(key=lambda item: item[:3])
        ranked = [entry for _, _, _, entry in candidates[:6]]
        class_paths = [entry["class_edges"] for entry in ranked]
        found = (ranked + overflow)[:max_paths]
        return found, class_paths

    def residual_class(anchor_term, anchor_nodes):
        if not question:
            return []
        covered = set(idx.docs.get(anchor_term, ())) if anchor_term in idx.docs else set()
        q_counts = Counter({w: c for w, c in tokens(question).items() if w not in covered})
        if not q_counts:
            return []
        scores = Counter()
        for w, x in idx.vector(q_counts).items():
            for t, y in idx.postings[w]:
                if t in idx.instantiated_classes:
                    scores[t] += x * y
        anchor_set = set(anchor_nodes)
        ranked_res = sorted(
            scores.items(),
            key=lambda kv: (
                -round(kv[1], 6),
                0 if kv[0] in idx.ontology_classes else 1,
                0 if str(kv[0]).startswith(str(BRICK)) else 1,
                idx.fmt(kv[0]),
            ),
        )
        for cls, _ in ranked_res[:6]:
            members = instances(cls)
            if members and not (set(members) & anchor_set) and (set(members) & set(idx.links)):
                return members
        return []

    found, class_paths = [], []
    resolved = [resolve(ep) for ep in endpoints]
    both_resolved = False
    lterm = rterm = None
    if len(resolved) == 2:
        (left, lterm, lprop), (right, rterm, rprop) = resolved
        both_resolved = (
            bool(left) and bool(right)
            and set(left) != set(right)
            and not lprop and not rprop
        )
        found, class_paths = search(left, right)
        if not found and question and not both_resolved:
            for nodes, term, _ in resolved:
                if nodes:
                    alt = residual_class(term, nodes)
                    cand, cand_cls = search(nodes, alt) if alt else ([], [])
                    if cand:
                        found, class_paths = cand, cand_cls
                        break
        if not found and (lprop or rprop):
            found, class_paths = search(left or (prop_owners(lprop) if lprop else []),
                                        right or (prop_owners(rprop) if rprop else []))
    if not found and question and not both_resolved:
        hits = [t for t, _ in idx.rank(question) if t not in idx.props]
        aliased = sorted(idx.literal_matches(question), key=idx.fmt)
        if aliased:
            alt = residual_class(aliased[0], aliased[:1])
            found, class_paths = search(aliased[:1], alt)
        if not found:
            primary_nodes, primary_term = (resolved[0][0], resolved[0][1]) if len(resolved) == 1 and resolved[0][0] else ([], None)
            if not primary_nodes:
                for c in hits:
                    if c in idx.instantiated_classes:
                        members = instances(c)
                        if set(members) & set(idx.links):
                            primary_nodes, primary_term = members, c
                            break
            if primary_nodes:
                alt = residual_class(primary_term, primary_nodes)
                found, class_paths = search(primary_nodes, alt)
    resolved_summary = [
        {"endpoint": ep, "term": idx.fmt(term), "instances": len(nodes)}
        for ep, (nodes, term, _) in zip(endpoints, resolved)
        if term is not None
    ]
    result = {"endpoints": endpoints, "resolved": resolved_summary, "class_paths": class_paths, "paths": found}
    if both_resolved and not found:
        result["note"] = f"No path within {cutoff} hops connects {idx.fmt(lterm)} and {idx.fmt(rterm)} in this graph."
    return result


PROPERTY_FORMAT = "entity_paths_v1"


def build_entity_properties(idx):
    """Index actual forward simple paths, never an inferred join of class-level edges."""
    g = idx.g
    roots = {s for s in idx.data_entities
             if not any(str(c).startswith(_META_NS) for c in idx.node_types[s])}

    @lru_cache(None)
    def name(term):
        return term.n3(g.namespace_manager)

    @lru_cache(None)
    def edges(node):
        return tuple(g.predicate_objects(node))

    @lru_cache(None)
    def types(node):
        return sorted(name(c) for c in g.objects(node, RDF.type) if isinstance(c, URIRef))

    class_uris = {name(c): c for c in idx.classes if isinstance(c, URIRef)}

    @lru_cache(None)
    def superclasses(cls_uri):
        seen, out, todo = {cls_uri}, [], deque([cls_uri])
        while todo:
            cur = todo.popleft()
            parents = sorted(
                (o for o in g.objects(cur, RDFS.subClassOf)
                 if isinstance(o, URIRef) and o not in seen and o not in idx.meta_types
                 and not str(o).startswith(_META_NS)),
                key=name,
            )
            for parent in parents:
                seen.add(parent)
                out.append(name(parent))
                todo.append(parent)
        return out

    def traversable(node):
        return (isinstance(node, BNode) or node in roots or
                (isinstance(node, URIRef) and node not in idx.classes and node not in idx.props
                 and not idx.node_types.get(node) and not str(node).startswith(_SCHEMA_DEF_NS)))

    entities, classes = {}, {}
    distinct = defaultdict(set)
    target_stats = defaultdict(dict)
    predicates = set()
    for root in sorted(roots, key=name):
        values = defaultdict(set)
        # Stop only on a repeated node within this branch. Shared nodes must
        # remain reachable from every sibling branch and every other root.
        stack = [(root, "", {root})]
        while stack:
            node, prefix, visited = stack.pop()
            for predicate, target in edges(node):
                prop = name(predicate)
                predicates.add(prop)
                path = prefix + prop
                if predicate == RDF.type:
                    if prefix:
                        values[path].add(target)
                    continue
                if target in visited:
                    continue
                values[path].add(target)
                if traversable(target):
                    stack.append((target, path + "/", visited | {target}))

        entities[name(root)] = {"types": types(root), "paths": sorted(values)}
        for cls in types(root):
            group = classes.setdefault(cls, {"instances": 0, "paths": {}})
            group["instances"] += 1
            for path, targets in values.items():
                entry = group["paths"].setdefault(path, {
                    "owners": 0, "max_values": 0, "kinds": set(), "target_types": set()})
                entry["owners"] += 1
                entry["max_values"] = max(entry["max_values"], len(targets))
                tc_counts = Counter()
                for obj in targets:
                    if isinstance(obj, Literal):
                        kind = name(obj.datatype or (RDF.langString if obj.language else XSD.string))
                        distinct[cls, path].add(obj)
                    else:
                        kind = "blank" if isinstance(obj, BNode) else "iri"
                        if not path.endswith("/rdf:type"):
                            obj_types = types(obj)
                            entry["target_types"].update(obj_types)
                            for tc in obj_types:
                                tc_counts[tc] += 1
                    entry["kinds"].add(kind)
                if tc_counts:
                    stats = target_stats[cls, path]
                    for tc, cnt in tc_counts.items():
                        stat = stats.setdefault(tc, {"owners": 0, "max_values": 0})
                        stat["owners"] += 1
                        stat["max_values"] = max(stat["max_values"], cnt)
    for cls, group in classes.items():
        supers = superclasses(class_uris[cls]) if cls in class_uris else []
        if supers:
            group["superclasses"] = supers
        for path, entry in group["paths"].items():
            for key in ("kinds", "target_types"):
                entry[key] = sorted(entry[key])
            if (cls, path) in distinct:
                entry["distinct_literals"] = len(distinct[cls, path])
            if (cls, path) in target_stats:
                entry["target_stats"] = {tc: target_stats[cls, path][tc]
                                         for tc in sorted(target_stats[cls, path])}
    used = set(predicates) | set(classes) | set(entities)
    for group in classes.values():
        used.update(group.get("superclasses", ()))
        for info in group["paths"].values():
            used.update(info["kinds"])
            used.update(info["target_types"])
    prefixes = {term.partition(":")[0] for term in used if not term.startswith("<")}
    return {"format": PROPERTY_FORMAT, "predicates": sorted(predicates),
            "prefixes": {p: str(ns) for p, ns in g.namespaces() if p in prefixes},
            "classes": classes, "entities": entities}


@_building_cache
def entity_properties(building):
    """Derive paths from the same in-memory TTL used for retrieval and execution."""
    if building not in SOURCES:
        return None
    catalog = build_entity_properties(index(building))
    catalog["source_sha256"] = _ttl_source(building)[1]
    return catalog


@_building_cache
def property_context(building):
    """Factor long routes at typed entities, retaining nested value paths and 1:1 leaf references."""
    catalog = entity_properties(building)
    split = lambda p: re.split(r"/(?![^<]*>)", p)
    # A named class with outgoing typed-IRI links is a non-leaf domain entity;
    # expose its fields under its own class instead of lifting them into parents.
    linked = {cls for cls, group in catalog["classes"].items()
              if any(len(split(path)) == 1 and "iri" in info["kinds"] and info["target_types"]
                     for path, info in group["paths"].items())}
    pred_max = defaultdict(int)
    target_in_preds = defaultdict(set)
    for group in catalog["classes"].values():
        for path, info in group["paths"].items():
            if len(split(path)) == 1 and "iri" in info["kinds"] and info["target_types"]:
                pred_max[path] = max(pred_max[path], info["max_values"])
                for target in info["target_types"]:
                    target_in_preds[target].add(path)

    def is_leaf_record(step_pred, step_info):
        targets = step_info["target_types"]
        return (len(targets) == 1 and targets[0] not in linked
                and pred_max[step_pred] == 1 and len(target_in_preds[targets[0]]) == 1)

    result = {}
    for cls, group in catalog["classes"].items():
        links, literals = {}, {}
        paths = group["paths"]
        for path, info in paths.items():
            if path.endswith("/rdf:type"):
                continue
            # A slash inside an absolute IRI is not a path separator.
            parts = split(path)
            via = [paths["/".join(parts[:i])] for i in range(1, len(parts))]
            named = [(parts[i - 1], via[i - 1]) for i in range(1, len(parts))
                     if "iri" in via[i - 1]["kinds"] and via[i - 1]["target_types"]]
            if not named and ("iri" in info["kinds"] or "blank" in info["kinds"]):
                links[path] = {
                    "owners": info["owners"],
                    "max_values": info["max_values"],
                    "targets": info.get("target_stats") or info["target_types"] or info["kinds"],
                }
            if "distinct_literals" in info:
                if not named:
                    literals[path] = {k: info[k] for k in ("owners", "max_values", "distinct_literals", "kinds")}
                elif len(named) == 1 and named[0][1] is via[0] and is_leaf_record(*named[0]):
                    item = {k: info[k] for k in ("owners", "max_values", "distinct_literals", "kinds")}
                    item["via"] = named[0][1]["target_types"]
                    literals[path] = item
        entry = {"instances": group["instances"]}
        if group.get("superclasses"):
            entry["superclasses"] = group["superclasses"]
        entry["links"] = links
        entry["values"] = literals
        result[cls] = entry
    return result


def schema(building, context):
    """Provide prefix definitions for the terms in the query context."""
    used = {"rdf", "rdfs", "xsd"}
    used.update(re.findall(r"(?<![\w:])([\w.-]+):(?=[\w])", json.dumps(context, ensure_ascii=False)))
    return {"prefixes": {p: str(ns) for p, ns in graph(building).namespaces()
                         if p in used or building in ("ifc", "union")}}


@lru_cache
def preview(building):
    g = graph(building)
    def label(node):
        for ref in g.objects(node,REF.hasExternalReference):
            key = g.value(ref,REF.ifcDatabaseID)
            if key:
                return str(key)
        return local(node)
    def edges(node):
        return [(p,t) for p,t in g.predicate_objects(node)
                if p in (BRICK.hasPoint,BRICK.feeds,BRICK.hasLocation,BRICK.hasPart,BRICK.isPartOf,BRICK.isLocationOf)
                and isinstance(t,URIRef)]
    owners = set(g.subjects(BRICK.hasPoint,None)) | set(g.subjects(BRICK.hasPart,None))
    if not owners:
        return None
    root = min(owners,key=lambda x:(-len(set(p for p,_ in edges(x))),-len(edges(x)),label(x)))
    def describe(t):
        return {"name":label(t),"type":local(g.value(t,RDF.type) or "Entity"),"uri":str(t)}
    siblings = defaultdict(list)
    for p,t in edges(root):
        siblings[local(p)].append(t)
    children = [{"relation":p,"count":len(ns),**describe(min(ns,key=str))} for p,ns in sorted(siblings.items())]
    return {"root":describe(root),"children":children}


def _worker_main():
    out = sys.stdout.buffer
    sys.stdout = sys.stderr
    for raw in sys.stdin.buffer:
        if not raw.strip():
            continue
        req = json.loads(raw.decode("utf-8"))
        building, sparql, timeout = req["building"], req["sparql"], float(req["timeout"])
        try:
            graph(building)
            out.write(b'{"stage":"loaded"}\n')
            out.flush()
        except Exception as exc:
            msg = json.dumps({"stage": "error", "kind": type(exc).__name__, "error": str(exc)}, ensure_ascii=False)
            out.write((msg + "\n").encode("utf-8"))
            out.flush()
            continue
        try:
            rows = _execute_local(building, sparql, timeout=timeout)
            msg = json.dumps({"ok": True, "rows": rows}, ensure_ascii=False)
        except Exception as exc:
            msg = json.dumps({"ok": False, "kind": type(exc).__name__, "error": str(exc)}, ensure_ascii=False)
        out.write((msg + "\n").encode("utf-8"))
        out.flush()


if __name__ == "__main__" and "--worker" in sys.argv:
    _worker_main()

