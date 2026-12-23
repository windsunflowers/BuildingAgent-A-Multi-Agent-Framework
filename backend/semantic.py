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
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import networkx as nx
from pyparsing import ParseResults
from rdflib import BNode, Graph, Literal, Namespace, RDF, RDFS, URIRef, Variable
from rdflib.paths import Path as RdfPath
from rdflib.plugins.sparql import CUSTOM_EVALS
from rdflib.plugins.sparql.evaluate import evalBGP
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


@lru_cache
def graph(building):
    if building in ("ifc", "union"):
        if not view_ready():
            raise ValueError("缺少已校验的 Core24 IFC RDF 视图")
        if building == "ifc":
            return Graph().parse(VIEW, format="turtle")
        return graph("TLVL") + graph("ifc")
    return Graph().parse(DATA / "02_Semantic_Model" / SOURCES[building], format="turtle")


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


def _eval_bgp_connected(ctx, part):
    if not getattr(_EXEC_STATE, "active", False):
        raise NotImplementedError()
    _check_deadline()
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


def projected_vars(building, sparql):
    g = graph(building)
    with PARSER_LOCK:
        parsed = parseQuery(sparql)
        if parsed[1].name != "SelectQuery":
            return []
        from rdflib.plugins.sparql.algebra import translateQuery
        query = translateQuery(parsed, initNs=dict(g.namespaces()))
    return [str(v) for v in (query.algebra.get("PV") or [])]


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
        self.ref_owners = defaultdict(list)
        for i, (owner, ref) in enumerate(sorted(g.subject_objects(REF.hasExternalReference), key=lambda t: (str(t[0]), str(t[1])))):
            self.ref_owners[ref].append(owner)
            if isinstance(ref,BNode):
                self.blank_labels[ref] = f"_:ref{i}"
        subjects = {s for s in g.subjects() if isinstance(s, URIRef)}
        self.aliases = {}
        for ref, name in g.subject_objects(REF.ifcDatabaseID):
            for owner in self.ref_owners.get(ref, ()):
                self.aliases[owner] = str(name)
        self.names = {}
        terms = self.classes | self.props | subjects
        for t in sorted(terms, key=str):
            if isinstance(t, URIRef):
                self.names[t] = t.n3(g.namespace_manager)
        self.docs = {t: tokens(self.aliases.get(t, local(t))) for t in self.names}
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
        for s,p,o in sorted(g, key=lambda triple: tuple(map(str, triple))):
            if not isinstance(o, Literal) and p != RDF.type:
                self.links.add_edge(s,o, triple=(s,p,o))
                if s in self.data_entities and o in self.data_entities:
                    for sc in self.node_types[s] - self.meta_types:
                        for oc in self.node_types[o] - self.meta_types:
                            edge = (sc, p, oc)
                            self.class_edges[sc].add(edge)
                            self.class_edges[oc].add(edge)

    def vector(self, counts):
        weights = {w: self.idf[w] * (1+math.log(n)) for w,n in counts.items() if w in self.idf}
        norm = math.sqrt(sum(x*x for x in weights.values())) or 1
        return {w: x/norm for w,x in weights.items()}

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

    def _type_key(self, node):
        return tuple(sorted(self.fmt(c) for c in self.node_types.get(node, ())))

    def _diverse_chains(self, items, limit=8):
        buckets = defaultdict(list)
        for owner, ref, pred, val in sorted(
                items, key=lambda x: (str(x[3]) == "", self._type_key(x[0]), str(x[0]), str(x[2]), str(x[3]))):
            buckets[self._type_key(owner)].append(
                f"{self.line((owner, REF.hasExternalReference, ref))} . {self.line((ref, pred, val))}")
        out, seen = [], set()
        keys = sorted(buckets)
        while len(out) < limit and any(buckets[k] for k in keys):
            for k in keys:
                if buckets[k] and len(out) < limit:
                    line = buckets[k].pop(0)
                    if line not in seen:
                        seen.add(line)
                        out.append(line)
        return out

    def context(self, t):
        g = self.g
        if t in self.props:
            if t == REF.hasExternalReference:
                chains = []
                for ref, owners in self.ref_owners.items():
                    props = sorted(
                        ((rp, rv) for rp, rv in g.predicate_objects(ref) if rp != RDF.type),
                        key=lambda x: (str(x[1]) == "", str(x[0]), str(x[1])))
                    if props:
                        rp, rv = props[0]
                        for owner in owners:
                            chains.append((owner, ref, rp, rv))
                if chains:
                    return self._diverse_chains(chains, 8)
            else:
                chains = [(owner, ref, t, val)
                          for ref, _, val in g.triples((None, t, None))
                          for owner in self.ref_owners.get(ref, ())]
                if chains:
                    return self._diverse_chains(chains, 8)
            triples = list(g.triples((None,t,None)))[:20]
        elif t in self.classes:
            insts = sorted((s for s in g.subjects(RDF.type, t) if s in self.data_entities), key=str)
            if not insts:
                insts = sorted(g.subjects(RDF.type, t), key=str)
            out = [self.line((s, RDF.type, t)) for s in insts[:4]]
            out.extend(sorted(self.line(row) for row in g.triples((t, RDFS.subClassOf, None)))[:3])
            # For abstract superclasses with 0 direct instances, surface instantiated subclasses and sample instances.
            if not insts and self.inst_subclasses.get(t):
                for sub in self.inst_subclasses[t][:4]:
                    out.append(f"{self.fmt(sub)} rdfs:subClassOf* {self.fmt(t)}")
                for sub in self.inst_subclasses[t][:2]:
                    sub_inst = next((s for s in sorted(g.subjects(RDF.type, sub), key=str) if s in self.data_entities), None)
                    if sub_inst is not None:
                        out.append(self.line((sub_inst, RDF.type, sub)))
            # Attach one representative instance's external-reference schema when present.
            for inst in insts:
                refs = list(g.objects(inst, REF.hasExternalReference))
                if not refs:
                    continue
                ref_lines = []
                for ref in refs[:1]:
                    for rp, rv in sorted(g.predicate_objects(ref), key=lambda x: (x[0] == RDF.type, str(x[1]) == "", str(x[0]))):
                        ref_lines.append(f"{self.line((inst, REF.hasExternalReference, ref))} . {self.line((ref, rp, rv))}")
                if ref_lines:
                    out.extend(ref_lines[:4])
                    break
            return list(dict.fromkeys(out))[:8]
        else:
            triples = list(g.triples((t,None,None))) + list(g.triples((None,None,t)))[:5]
            for ref in g.objects(t, REF.hasExternalReference):
                triples.extend(g.triples((ref,None,None)))
        return sorted({self.line(row) for row in triples},
                      key=lambda x: ("ref:" not in x and "ifc" not in x and "rdf:type" not in x, x))[:8]


@lru_cache
def index(building):
    return Index(building)


def vg_rag_tool(building, text, k=5):
    idx = index(building)
    ranked = idx.rank(text)
    groups = {"classes": [], "entities": [], "properties": []}
    fallback_classes = []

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
            if len(groups["entities"]) < k:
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

    def walk(node):
        if not isinstance(node, CompValue):
            return
        if node.name == "BGP":
            for s, p, o in node.triples:
                if p == RDF.type and isinstance(o, URIRef):
                    direct = idx.direct_counts.get(o, 0)
                    subs = idx.inst_subclasses.get(o, [])
                    if direct == 0 and subs:
                        total = sum(idx.direct_counts[c] for c in subs)
                        sample = ", ".join(idx.fmt(c) for c in subs[:4])
                        add(f"Class {idx.fmt(o)} has 0 direct rdf:type instances but {total} subclass instances "
                            f"({sample}); use rdf:type/rdfs:subClassOf* {idx.fmt(o)} instead of bare rdf:type.")
                    elif o in idx.classes and direct == 0 and not subs:
                        add(f"Class {idx.fmt(o)} has 0 instances in this graph; choose an instantiated class from vg_rag_tool/schema.")
                elif isinstance(p, URIRef) and p != RDF.type:
                    if isinstance(s, URIRef) and s in idx.data_entities and not any(g.triples((s, p, None))):
                        add(f"Entity {idx.fmt(s)} has no outgoing {idx.fmt(p)} triples in this graph; "
                            "remove unverified Building containment or hardcoded example URIs.")
                    if isinstance(o, URIRef) and o in idx.data_entities and not any(g.triples((None, p, o))):
                        add(f"Entity {idx.fmt(o)} has no incoming {idx.fmt(p)} triples in this graph; "
                            "remove unverified Building containment or hardcoded example URIs.")
        for child in node.values():
            if isinstance(child, CompValue):
                walk(child)

    walk(query.algebra)
    return " ".join(hints[:4]) if hints else None


def class_relations_tool(building, class_terms, limit=24):
    idx = index(building)
    by_name = {name: uri for uri, name in idx.names.items() if uri in idx.classes}
    seeds = {by_name[t] for t in class_terms if t in by_name}
    if not seeds:
        return []
    direct, neighbors = set(), set()
    for c in seeds:
        for e in idx.class_edges.get(c, ()):
            direct.add(e)
            neighbors.add(e[0])
            neighbors.add(e[2])
    bridge = {e for c in neighbors - seeds for e in idx.class_edges.get(c, ())
              if e[0] in neighbors and e[2] in neighbors and e not in direct}
    def rank_edge(e):
        line = idx.line(e)
        return (e not in direct, not (e[1].startswith(str(BRICK)) or e[1].startswith(str(REF))), line)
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
            owners = idx.ref_owners.get(s)
            if owners:
                nodes.update(owners)
            elif s in idx.links:
                nodes.add(s)
        return sorted(nodes, key=str)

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
        # Restrict diversity selection to shortest-length paths and round-robin across intermediate classes
        # so one equipment type (e.g. AHU01 with 6 sensor subtypes) never crowds out VAV/Chiller templates.
        min_len = len(choices[0])
        shortest = [p for p in choices if len(p) == min_len]
        buckets = defaultdict(list)
        overflow, seen_templates = [], set()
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
                buckets[mid].append(entry)
            elif len(overflow) < max_paths:
                overflow.append(entry)
        diverse, class_paths = [], []
        keys = sorted(buckets)
        while len(class_paths) < 6 and any(buckets[k] for k in keys):
            for k in keys:
                if buckets[k] and len(class_paths) < 6:
                    entry = buckets[k].pop(0)
                    class_paths.append(entry["class_edges"])
                    if len(diverse) < max_paths:
                        diverse.append(entry)
        found = (diverse + overflow)[:max_paths]
        return found, class_paths

    def only_ext_ref(found):
        return bool(found) and all(len(p["example_edges"]) == 1 and "ref:hasExternalReference" in p["example_edges"][0] for p in found)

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
                if t in idx.instantiated_classes and t != REF.IFCReference:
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
            and lterm != REF.IFCReference and rterm != REF.IFCReference
            and set(left) != set(right)
            and not lprop and not rprop
        )
        found, class_paths = search(left, right)
        if (not found or only_ext_ref(found)) and question and not (both_resolved and not found):
            for nodes, term, _ in resolved:
                if nodes and term != REF.IFCReference:
                    alt = residual_class(term, nodes)
                    cand, cand_cls = search(nodes, alt) if alt else ([], [])
                    if cand and not only_ext_ref(cand):
                        found, class_paths = cand, cand_cls
                        break
        if not found and (lprop or rprop):
            found, class_paths = search(left or (prop_owners(lprop) if lprop else []),
                                        right or (prop_owners(rprop) if rprop else []))
    if not found and question and not both_resolved:
        hits = [t for t, _ in idx.rank(question) if t not in idx.props]
        aliased = [n for n in hits if n in idx.aliases]
        if aliased:
            alt = residual_class(aliased[0], aliased[:1])
            found, class_paths = search(aliased[:1], alt)
        if not found:
            primary_nodes, primary_term = (resolved[0][0], resolved[0][1]) if len(resolved) == 1 and resolved[0][0] else ([], None)
            if not primary_nodes:
                for c in hits:
                    if c in idx.instantiated_classes and c != REF.IFCReference:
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


def schema(building):
    idx = index(building)
    g = idx.g
    prefixes = {p:str(ns) for p,ns in g.namespaces() if p in
                ("ref","brick","bldg","ext","rdf","rdfs","xsd","om","ns2","owl","s4bldg","saref","rec","f","c")}
    inst = sorted(idx.fmt(t) for t in idx.instantiated_classes if t in idx.names)
    extra = sorted({idx.fmt(t) for t in g.objects(None, RDF.type) if t in idx.names} - set(inst))
    return {"prefixes": prefixes, "classes": (inst + extra)[:100],
            "properties": sorted(idx.fmt(t) for t in idx.props)}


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


# Local QA projection and graph context.
SMALL_GRAPH = 2048
FULL_GRAPH_CHARS = 100_000
FIELDS = (REF.ifcName, REF.ifcGlobalID, REF.ifcDatabaseID, REF.hasTimeseriesId)


@lru_cache
def graph_context(building):
    """Index actual owner → reference → literal paths, including partial coverage."""
    g = graph(building)
    idx = index(building)
    owners = defaultdict(lambda: defaultdict(list))
    coverage = defaultdict(lambda: defaultdict(set))
    for owner, ref in g.subject_objects(REF.hasExternalReference):
        for field, value in g.predicate_objects(ref):
            if field not in FIELDS:
                continue
            # Count every path, even malformed or blank targets that a join would also return.
            owners[str(owner)][field].append(value)
            if isinstance(value, Literal) and str(value).strip():
                for cls in idx.node_types.get(owner, ()):
                    coverage[field][idx.fmt(cls)].add(owner)
    context = {"external_references": {
        "via": str(REF.hasExternalReference),
        "literal_paths": {str(field): {cls: len(group) for cls, group in sorted(classes.items())}
                          for field, classes in sorted(coverage.items())},
    }}
    if len(g) <= SMALL_GRAPH:
        props = defaultdict(set)
        for entity, cls in g.subject_objects(RDF.type):
            props[idx.fmt(cls)].update(idx.fmt(p) for p in g.predicates(entity))
        context["class_properties"] = {k: sorted(v) for k, v in sorted(props.items())}
    return context, dict(owners)


@lru_cache
def full_graph(building):
    g = graph(building)
    if len(g) <= SMALL_GRAPH:
        ttl = g.serialize(format="turtle")
        if len(ttl) <= FULL_GRAPH_CHARS:
            return ttl
    return None


# Only edit a plain outer SELECT. Use the SPARQL parser for scope and projection checks.
_HEAD = re.compile(r"(?is)\A(?:\s*(?:PREFIX\s+[\w.-]*:\s*<[^>]*>|BASE\s*<[^>]*>))*"
                   r"\s*SELECT\s+(?:(?:DISTINCT|REDUCED)\s+)?"
                   r"(?P<cols>[?$]\w+(?:\s+[?$]\w+)*)\s+(?:WHERE\s*)?(?P<body>\{)")
_STREAM = re.compile(r"time[\s_-]*series|data[\s_-]*(?:streams?|series)|时序|时间序列|数据流", re.I)
_ZONE = re.compile(r"\bzones?\b|分区|区域|温区", re.I)
_SETPOINT = re.compile(r"set[ -]?points?|设定点|设定值", re.I)
_GUID = re.compile(r"\b(?:ifc[ _-]?)?(?:guids?|global[ _-]?ids?)\b|全局标识", re.I)
_NAME = re.compile(r"\b(?:ifc[ _-]?(?:names?|references?|identifiers?|ids?)|zones?(?:['’]s)?\s+(?:names?|ids?))\b|名称|名字|IFC标识", re.I)
_URI = re.compile(r"\b(?:uris?|iris?|urls?)\b|资源标识符", re.I)
_ONLY = re.compile(r"\b(?:only|just|solely)\b|只要|仅返回|仅列出", re.I)


def plain_columns(query):
    """Column names for explicit variable-only SELECTs, including unbound variables."""
    match = _HEAD.match(query)
    if match:
        return [v[1:] for v in match["cols"].split()]
    return None


def _identifier_intent(question):
    if _URI.search(question) or re.search(r"\b(?:readings?|numeric values?|actual values?)\b|读数|实测值|数值", question, re.I):
        return None, False, False
    zone = bool(_ZONE.search(question))
    stream = bool(_STREAM.search(question))
    grouped = zone and (stream or bool(_SETPOINT.search(question))) and not _ONLY.search(question)
    field = REF.ifcGlobalID if _GUID.search(question) else REF.ifcName if _NAME.search(question) or grouped else None
    if re.search(r"database[ _-]?ids?|数据库编号", question, re.I):
        field = REF.ifcDatabaseID
    return field, stream, grouped


def _one_to_one(uris, owners, field):
    """Never multiply rows, lose unreferenced owners, or collapse distinct entities."""
    values = {}
    for uri in set(uris):
        matches = owners.get(uri, {}).get(field, ())
        if len(matches) != 1 or not isinstance(matches[0], Literal) or not str(matches[0]).strip():
            return None
        values[uri] = str(matches[0])
    if len(set(values.values())) != len(values):
        return None
    return [values[uri] for uri in uris]


def _resolve(building, rows, intent, answers, variables, used, trace):
    field, stream, grouped = intent
    owners = graph_context(building)[1]
    g = graph(building)
    entities, literals, zones = {}, {}, []
    for col in variables:
        if all(row.get(col, {}).get("type") == "uri" for row in rows):
            values = [row[col]["value"] for row in rows]
            entities[col] = values
            if all(any(t == BRICK.Zone or local(t).endswith("_Zone")
                       for t in g.objects(URIRef(v), RDF.type)) for v in set(values)):
                zones.append(col)
        elif all(row.get(col, {}).get("type") == "literal" for row in rows):
            literals[col] = [row[col]["value"] for row in rows]

    def existing(col, prop):
        values = _one_to_one(entities[col], owners, prop)
        return next((k for k, v in literals.items() if v == values), None)

    # "Zone" can also qualify a point class. An implicit stream mapping needs
    # both a real grouping owner and a referenced point in these same bindings.
    points = [k for k, uris in entities.items() if any(REF.hasTimeseriesId in owners.get(u, {}) for u in uris)]
    if grouped and not (len(zones) == 1 and points and
                        any(field in owners.get(v, {}) for v in entities[zones[0]])):
        if not stream:
            return answers, []
        grouped = False
    targets = []
    if field:
        candidates = zones if grouped or zones else [k for k in entities if k in answers and
                                                      any(field in owners.get(u, {}) for u in entities[k])]
        if len(candidates) == 1:
            targets.append((candidates[0], field))
    if stream or grouped:
        targets.extend((k, REF.hasTimeseriesId) for k in points if len(points) == 1 or k in answers)

    joins = []
    for owner, prop in targets:
        current = existing(owner, prop)
        replace = {owner}
        if prop == REF.ifcName:
            replace.add(existing(owner, REF.ifcGlobalID))
        elif prop == REF.ifcGlobalID:
            replace.add(existing(owner, REF.ifcName))
        if current in answers:
            continue
        if not replace.intersection(answers) and not grouped:
            continue
        if not _one_to_one(entities[owner], owners, prop):
            trace.setdefault("projection_notes", []).append(
                f"?{owner} 的 {local(prop)} 缺失、多值或重名，保留原投影")
            continue
        if not current:
            current = owner + "_" + local(prop)
            while current in used:
                current += "_"
            used.add(current)
            joins.append(f"?{owner} <{REF.hasExternalReference}>/<{prop}> ?{current} .")
        if replace.intersection(answers):
            answers = [current if col in replace else col for col in answers]
        elif prop == REF.hasTimeseriesId:
            answers.append(current)
        else:
            answers.insert(0, current)
        trace.setdefault("resolved_identifiers", {})[current] = {"owner": owner, "property": str(prop)}
    return list(dict.fromkeys(answers)), joins


def prepare_projection(building, question, draft, trace):
    """Return executable answer SPARQL. Evidence is isolated from downstream answer rows."""
    q = draft.sparql
    match = _HEAD.match(q)
    if not match:
        return q
    parsed = _validate_sparql(building, q)[1]
    if any(k in parsed for k in ("groupby", "having", "limitoffset", "valuesClause", "orderby")):
        return q
    projected = [str(v.var) for v in parsed.projection]
    if projected != plain_columns(q):
        return q
    bound = list(dict.fromkeys(str(v) for part in (parsed.where.part or []) if part.name == "TriplesBlock"
                              for triple in part.triples for v in triple if isinstance(v, Variable)))
    allowed = set(projected + bound)

    def names(items):
        return list(dict.fromkeys(v.removeprefix("?").removeprefix("$") for v in items))

    evidence = names(draft.evidence_variables)
    answers = names(draft.answer_variables) or [v for v in projected if v not in evidence]
    if not answers or not set(answers) <= allowed or set(answers).intersection(evidence):
        raise ValueError("Invalid answer_variables. Use bound SELECT variables and separate evidence_variables.")
    intent = _identifier_intent(question)
    enrich = (intent[0] or intent[1]) and q.endswith("}")
    variables = list(dict.fromkeys(projected + answers + [k for k in evidence if k in allowed] +
                                   (bound if enrich else [])))

    def select(columns):
        return q[:match.start("cols")] + " ".join("?" + v for v in columns) + q[match.end("cols"):]

    joins = []
    if set(variables) != set(answers) or enrich:
        probe = select(variables)
        try:
            rows = execute(building, probe)
        except Exception as exc:
            # A larger, optional evidence query must not prevent an independent answer.
            trace["evidence_error"] = str(exc)[:300]
        else:
            if rows and enrich:
                answers, joins = _resolve(building, rows, intent, answers, variables,
                                         set(re.findall(r"[?$](\w+)", q)), trace)
            if set(variables) != set(answers) or joins:
                trace["tool_calls"].append("execute_evidence")
                trace.update(evidence_sparql=probe, evidence_rows=rows[:80], evidence_count=len(rows))
    final = select(answers) if answers != projected else q
    if joins:
        start = _HEAD.match(final).start("body")
        # Join against the complete original pattern; do not move FILTERs or OPTIONALs.
        final = final[:start] + "{\n" + final[start:] + "\n" + "\n".join(joins) + "\n}"
    trace["answer_variables"] = answers
    trace["evidence_variables"] = [v for v in variables if v not in answers]
    return final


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

