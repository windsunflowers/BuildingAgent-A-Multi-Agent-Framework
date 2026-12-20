"""Native IFC and operational data connectors. No guesses for ambiguous headers."""
import math
import re
from collections import defaultdict
from datetime import datetime, timedelta
from functools import lru_cache
from statistics import fmean
from threading import Lock

from .config import DATA
from .semantic import REF, BRICK, graph, local, flatten

IFC = DATA / "01_BIM/TLVL_IFC_Model.ifc"
IFC_LOCK = Lock()
XLSX = DATA / "03_Time_Series/TLVL_Time_Series.xlsx"
UNMOUNTED = {"status":"unmounted", "message":"未挂载外部数据源"}


def anchors(building, rows):
    ids = {v for row in flatten(rows) for v in row.values()}
    g = graph(building)
    points, guids = set(), set()
    for owner, ref in g.subject_objects(REF.hasExternalReference):
        gid = g.value(ref, REF.ifcGlobalID)
        name = g.value(ref, REF.ifcDatabaseID)
        if gid and ids.intersection({str(owner), local(owner), str(gid), str(name) if name else ""}):
            guids.add(str(gid))
    for p in g.objects(None, BRICK.hasPoint):
        if str(p) in ids or local(p) in ids:
            points.add(local(p))
    return sorted(points), sorted(guids)


@lru_cache
def ifc_model():
    import ifcopenshell
    return ifcopenshell.open(str(IFC))


def bim_info_retrieval_tool(building, guids, ifc_type="", *, question=""):
    if building != "TLVL" or not IFC.is_file():
        return UNMOUNTED
    # The cached native model and its lazy attribute reads share a single handle.
    with IFC_LOCK:
        return _read_ifc(guids, ifc_type, question)


def _read_ifc(guids, ifc_type, question):
    import ifcopenshell.util.element as element
    model = ifc_model()
    missing, items = [], []
    for guid in guids:
        try:
            items.append(model.by_guid(guid))
        except RuntimeError:
            missing.append(guid)
    if not guids and re.fullmatch(r"Ifc[A-Za-z0-9]+", ifc_type or ""):
        try:
            items = model.by_type(ifc_type)
        except RuntimeError:
            return {"status":"unresolved","message":"IFC 类型无效"}
    if question and ifc_type and items:
        tags = set(re.findall(r"\b\d{5,}\b", question))
        if tags:
            items = [o for o in items if str(getattr(o,"Tag",None)) in tags]
    records = []
    for obj in items[:40]:
        fields = {key:getattr(obj, key, None) for key in ("GlobalId","Name","Tag","Elevation")}
        records.append({"step":obj.id(), "type":obj.is_a(), **fields,
                        "psets":element.get_psets(obj) if obj.is_a("IfcObjectDefinition") else {}})
    if question and len(items)>40:
        from collections import Counter
        quantities = defaultdict(list)
        for obj in items:
            if obj.is_a("IfcObjectDefinition"):
                for pset, props in element.get_psets(obj, qtos_only=True).items():
                    for key,value in props.items():
                        if key != "id" and type(value) in (int,float):
                            quantities[f"{pset}.{key}"].append(value)
        return {"status":"partial","source":IFC.name,"length_unit":"mm","count":len(items),
                "types":dict(Counter(o.is_a() for o in items)), "truncated":True,"records":records[:3],
                "quantities":{k:{"sum":math.fsum(v),"present":len(v)} for k,v in quantities.items()}}
    if question and ifc_type and not guids and not items and not re.search(r"\b\d{5,}\b",question):
        return {"status":"ok","source":IFC.name,"ifc_type":ifc_type,"count":0,"records":[]}
    return {"status":"partial" if missing or len(items)>40 else "ok" if items else "unresolved",
            "source":IFC.name, "length_unit":"mm", "count":len(items), "missing":missing,
            "truncated":len(items)>40, "records":records}


def normalized(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


@lru_cache
def sheet():
    from openpyxl import load_workbook
    book = load_workbook(XLSX, read_only=True, data_only=True)
    try:
        it = book.active.values
        header = next(it)
        lookup = defaultdict(list)
        for i, name in enumerate(header):
            if name:
                lookup[normalized(name)].append(i)
        rows = []
        for row in it:
            if row[0]:
                dt = datetime.strptime(row[0], "%m/%d/%y, %I:%M:%S %p CST")
                rows.append((dt, row))
        return header, lookup, rows
    finally:
        book.close()


def time_series_retrieval_tool(building, points, start="", end=""):
    if building != "TLVL" or not XLSX.is_file():
        return UNMOUNTED
    if not points:
        return {"status":"unresolved","message":"查询未返回可关联的测点 URI"}
    header, lookup, rows = sheet()
    lo = datetime.fromisoformat(start) if start else rows[0][0]
    hi = datetime.fromisoformat(end) if end else rows[-1][0]
    if len(end) == 10:
        hi += timedelta(days=1, microseconds=-1)
    if lo.tzinfo or hi.tzinfo or hi < lo:
        return {"status":"unresolved","message":"请按表中 CST 本地时间指定有效的起止范围"}
    window = [(dt,r) for dt,r in rows if lo <= dt <= hi]
    series, issues = {}, {}
    for point in points:
        columns = lookup.get(normalized(point), [])
        # The graph also contains suffixed duplicates such as Voltage_L1_1.
        if not columns and point.endswith("_1") and len(lookup.get(normalized(point[:-2]), [])) > 1:
            columns = lookup[normalized(point[:-2])]
        if len(columns) != 1:
            issues[point] = {"reason":"同名列歧义" if columns else "未匹配列", "columns":[c+1 for c in columns]}
            continue
        j = columns[0]
        values = [r[j] if type(r[j]) in (float,int) and math.isfinite(r[j]) else None for _,r in window]
        observed = [v for v in values if v is not None]
        if not observed:
            issues[point] = {"reason":"所选时间段没有有效读数"}
            continue
        series[point] = {"column":header[j], "column_index":j+1, "count":len(observed),
                         "min":min(observed), "max":max(observed), "mean":fmean(observed), "values":values}
    return {"status":"partial" if issues and series else "unresolved" if not series else "ok",
            "source":XLSX.name,"timezone_label":"CST","issues":issues, "series":series,
            "timestamps":[dt.isoformat(" ",timespec="minutes") for dt,_ in window]}


def analyse(external, rows):
    ts = external.get("timeseries", {})
    if ts.get("series"):
        dates = ts["timestamps"]
        return {"tooltip":{"trigger":"axis"}, "legend":{"type":"scroll"},
                "grid":{"left":54,"right":24,"bottom":66,"top":48},
                "xAxis":{"type":"category","data":dates}, "yAxis":{"type":"value","scale":True},
                "dataZoom":[{"type":"slider","height":16,"bottom":10}],
                "series":[{"name":k,"type":"line","showSymbol":False,"data":v["values"]}
                          for k,v in ts["series"].items()]}
    if rows and len(rows) <= 100:
        nums = [k for k,v in rows[0].items() if v.get("datatype","").split("#")[-1] in
                ("integer","decimal","double","float","int","nonNegativeInteger")]
        if nums:
            labels = [" / ".join(local(v["value"]) for k,v in r.items() if k not in nums) or "合计" for r in rows]
            def number(x):
                try:
                    v = float(x)
                    return v if math.isfinite(v) else None
                except (ValueError,TypeError):
                    return None
            return {"tooltip":{"trigger":"axis"},"legend":{"type":"scroll"},
                    "xAxis":{"type":"category","data":labels},"yAxis":{"type":"value"},
                    "series":[{"type":"bar","name":k,"data":[number(r.get(k,{}).get("value")) for r in rows]} for k in nums]}


def digest(external):
    evidence = dict(external)
    if "timeseries" in evidence:
        ts = evidence["timeseries"]
        dates = ts.get("timestamps", [])
        evidence["timeseries"] = {**ts,"timestamps":dates[:1]+dates[-1:],
                                   "series":{k:{f:v for f,v in info.items() if f != "values"}
                                             for k,info in ts.get("series",{}).items()}}
    return evidence
