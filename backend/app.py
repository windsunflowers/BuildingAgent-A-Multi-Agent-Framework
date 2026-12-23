import json
from queue import Queue, Empty
from threading import Thread
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import config as cfg
from .agents import Ask, ask
from .external import IFC, XLSX
from .semantic import graph, view_ready, preview, full_graph

app = FastAPI(title="BuildingAgent", version="1.0")
app.add_middleware(TrustedHostMiddleware,allowed_hosts=["localhost","127.0.0.1","testserver"])


@app.get("/api/config")
def config():
    return {"model":cfg.CHAT,"models":list(cfg.MODEL_CHOICES),
            "configured":bool(cfg.KEY and cfg.CHAT),
            "llm_concurrency":cfg.CONCURRENCY,
            "full_graph_buildings":[k for k in cfg.SOURCES if full_graph(k)],
            "buildings":cfg.SOURCES,
            "sources":{"ifc":IFC.is_file(),"timeseries":XLSX.is_file(),"view":view_ready()}}


@app.get("/api/graph/{building}")
def info(building:str):
    if building not in cfg.SOURCES:
        raise HTTPException(404)
    g = graph(building)
    return {"triples":len(g),"subjects":len(set(g.subjects())),"predicates":len(set(g.predicates())),
            "preview":preview(building)}


@app.post("/api/ask")
def qa(req:Ask):
    try:
        return ask(req)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/api/stream")
def stream(req:Ask):
    def events():
        queue = Queue()
        def produce():
            try:
                result = ask(req,lambda e:queue.put(("node",e)))
                result.pop("trace")
                queue.put(("final",result))
            except Exception as exc:
                queue.put(("failure",{"error":str(exc)[:400]}))
        Thread(target=produce,daemon=True).start()
        while True:
            try:
                kind, data = queue.get(timeout=10)
            except Empty:
                yield ": keepalive\n\n"
                continue
            yield f"event: {kind}\ndata: {json.dumps(data,ensure_ascii=False)}\n\n"
            if kind != "node":
                break
    return StreamingResponse(events(),media_type="text/event-stream",
                             headers={"Cache-Control":"no-cache","X-Accel-Buffering":"no"})
