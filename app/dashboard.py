"""Local web adapter for the Seminar 6 pipeline. Never persist uploaded profiles."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import time
import secrets
from threading import Thread, Timer
from functools import lru_cache
from io import BytesIO, StringIO
from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd
from flask import Flask, request, abort, send_file
from werkzeug.exceptions import HTTPException

from drift_analyzer.agents.session import load_descriptions
from drift_analyzer.analyzer import analyze
from drift_analyzer.inject import LEVELS, Scenario, inject
from drift_analyzer.schema import infer_schema, schema_check
from drift_analyzer.synthea import disjoint_patients

BASE = Path(__file__).parent
DATA = BASE / "data/processed/synthea_covid10k"
RESULTS = BASE / "results"
FIRST = RESULTS / "first_results"
SAVED = pd.read_csv(FIRST / "summary.csv").set_index("comparison")
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024**2
busy = Lock()


@app.errorhandler(HTTPException)
def problem(error):
    return {"error": error.description}, error.code


@app.after_request
def headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'"
    return response


@app.get("/")
def home():
    return app.send_static_file("index.html")


def records(frame):
    return frame.astype(object).where(frame.notna(), None).to_dict("records")


def read_batch(name):
    return pd.read_csv(DATA / (name + ".csv"), index_col=0)


def natural(key):
    row = SAVED.loc[key]
    return disjoint_patients(read_batch(row.reference), read_batch(row.current), seed=7)


def pack(a, b, features, tests, models, seconds, names, **meta):
    rows = records(features)
    for r in rows:
        col = r["feature"]
        r["name"] = names.get(col, col)
        if r["kind"] == "numeric":
            values = pd.concat([a[col], b[col]]).dropna()
            r["quantiles"] = [[float(v) for v in x[col].dropna().quantile(np.linspace(0,1,21))]
                              if x[col].notna().any() else [None]*21 for x in (a,b)]
            edges = np.unique(np.quantile(values, np.linspace(0, 1, 11)))
            if 1 < values.nunique() <= 12:
                levels = np.sort(values.unique()).astype(float)
                edges = np.r_[levels, levels[-1]+1]
            if len(edges) < 2:
                edges = np.array([values.min(), values.min() + 1])
            r["edges"] = edges.tolist()
            r["bins"] = [np.histogram(x[col].dropna(), edges)[0].tolist() for x in (a,b)]
        else:
            counts = pd.concat([x[col].value_counts() for x in (a,b)], axis=1).fillna(0)
            r["labels"] = list(map(str, counts.index))
            r["bins"] = counts.T.values.tolist()
    return dict(features=rows, tests=records(tests), models=models, seconds=seconds,
                eligible=len(a.columns.union(b.columns)), sizes=[len(a),len(b)], **meta)


MIMIC = DATA.parent / "mimic"
MIMIC_NAMES = dict(age_years="Anchor age (years)",gender="Gender",insurance="Insurance",
                   admission_type="Admission type",n_emergency="ED registration (0/1)",
                   inpatient_days="Admission length (days)",n_procedures="Coded procedures",
                   prescription_rows="Prescription records",drug_names="Distinct drug names")


def clinical(alpha=.05):
    a,b = [pd.read_csv(MIMIC / f"{year}.csv") for year in (2011,2014)]
    rep = analyze(a,b,seed=7,alpha=alpha,descriptions=MIMIC_NAMES)
    return pack(a,b,rep.features,rep.tests,{k:[v.auc,v.p_value] for k,v in rep.classifiers.items()},
                rep.timings["total"],MIMIC_NAMES,key="mimic",seed=7,alpha=alpha,
                files=["Anchor 2011-13","Anchor 2014-16"],
                provenance="Johnson et al. MIMIC-IV Clinical Database Demo 2.2, PhysioNet, ODbL 1.0, https://doi.org/10.13026/dp1f-ex47. First recorded admission by anchor group, not admission year.")


@app.get("/api/example/<key>")
@lru_cache(maxsize=3)
def example(key):
    if key == "mimic":
        return dict(clinical(),cached=True)
    if key not in SAVED.index:
        abort(404)
    row = SAVED.loc[key]
    folder = FIRST / key
    models = {k:[row["auc_"+k],row["p_"+k]] for k in ("logreg","tree","hgb")}
    return pack(*natural(key), pd.read_csv(folder/"features.csv"), pd.read_csv(folder/"tests.csv"),
                models, row.seconds_total, load_descriptions(DATA/"vocabulary.json"),
                key=key, alpha=.05, saved=True, seed=7)


@app.get("/api/studies")
def studies():
    return dict(shifts=list(LEVELS), agents=agent_available())


@app.get("/sample/<window>")
def sample(window):
    if window not in ("W1_2019_summer","W2_2019_autumn","W3_2020_spring"):
        abort(404)
    return send_file(DATA/(window+".csv"), as_attachment=True)


def upload(field):
    data = request.files[field].read()
    header = next(csv.reader(StringIO(data.decode("utf-8-sig"))), [])
    if "patient_id" not in header or len(header) != len(set(header)) or not 2 <= len(header) <= 101:
        abort(400, "Include patient_id and 1–100 features with unique column names.")
    frame = pd.read_csv(BytesIO(data), dtype={"patient_id": str}, nrows=15001)
    if frame.patient_id.isna().any() or frame.patient_id.duplicated().any() or len(frame)>15000:
        abort(400,"Use one row per patient, unique nonempty IDs and at most 15,000 rows per file.")
    return frame.set_index("patient_id")


def custom():
    a,b = disjoint_patients(upload("reference"),upload("current"),seed=7)
    if min(len(a),len(b)) < 30:
        abort(400,"At least 30 patients per batch must remain after separating shared IDs.")
    check = schema_check(a,b)
    for issue in ("only_in_reference","only_in_current","type_mismatch"):
        if check[issue]:
            abort(400, issue.replace("_"," ").capitalize()+": "+", ".join(check[issue][:8]))
    both = pd.concat([a,b])
    if both.isna().all().any() or np.isinf(both.select_dtypes("number")).any().any():
        abort(400,"Remove empty columns or infinite values.")
    cats = [s.name for s in infer_schema(a) if s.kind=="categorical"]
    if both[cats].nunique().sum()>250:
        abort(400,"Too many categories (250 total maximum). Remove identifiers and free text.")
    return a,b


def batches(key):
    seed = 7
    extra = {}
    vocab = DATA/"vocabulary.json"
    if key == "mimic":
        return (*[pd.read_csv(MIMIC / f"{year}.csv") for year in (2011,2014)], MIMIC_NAMES, seed, extra)
    if key in SAVED.index:
        a,b = natural(key)
    elif key == "custom":
        a,b = custom()
        extra["files"] = [request.files[k].filename for k in ("reference","current")]
    elif key == "experiment":
        shift = request.form["shift"]
        n,level,seed = (int(request.form[k]) for k in ("n","level","seed"))
        if shift not in [*LEVELS,"mixed","none"] or n not in (250,500,1000,2000) or level not in range(1,5) or not 0<=seed<=999999:
            abort(400,"Invalid experiment settings.")
        pool = read_batch("pool_W1_own_vocabulary")
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(pool),2*n,replace=False)
        a,b = pool.iloc[idx[:n]],pool.iloc[idx[n:]]
        scenario = Scenario(shift,level,3 if shift=="mixed" else 2)
        b,_,log = inject(b,a,infer_schema(pool),scenario,rng)
        vocab = DATA/"pool_vocabulary.json"
        extra.update(log=log,shift=shift,level=level if shift!="none" else 0)
    else:
        abort(400,"Unknown comparison.")
    return a,b,load_descriptions(vocab) if key!="custom" else {},seed,extra


@app.post("/api/run")
def run():
    if request.headers.get("X-Analyzer") != "1":
        abort(403)
    if not busy.acquire(False):
        abort(409,"Analysis in progress. Try again shortly.")
    try:
        key = request.form["key"]
        alpha = .0125 if request.form.get("revision") == "2" else .05
        if key == "mimic":
            return clinical(alpha)
        a,b,names,seed,extra = batches(key)
        rep = analyze(a,b,alpha=alpha,seed=seed,descriptions=names)
        return pack(a,b,rep.features,rep.tests,{k:[v.auc,v.p_value] for k,v in rep.classifiers.items()},
                    rep.timings["total"],rep.descriptions,key=key,seed=seed,alpha=alpha,**extra)
    except (ValueError,TypeError,csv.Error,IndexError):
        abort(400,"Check both UTF-8 CSVs for consistent numeric and categorical profile columns.")
    finally:
        busy.release()



jobs = {}
jobs_lock = Lock()


def agent_available():
    if (request.remote_addr not in ("127.0.0.1", "::1") or
            request.host.split(":")[0] not in ("localhost", "127.0.0.1") or
            os.getenv("DASHBOARD_HOST","127.0.0.1") not in ("localhost","127.0.0.1")):
        return False
    try:
        from drift_analyzer.agents.config import has_api_key, load_settings, provider_of
        import langchain_google_genai
        from drift_analyzer.agents.graph import ReviewRun
        model = load_settings().model
        return provider_of(model)=="google_genai" and model.split(":")[-1].startswith("gemini-") and has_api_key()
    except (ImportError, ValueError):
        return False


def start_review(job):
    from drift_analyzer.agents.graph import run_pipeline
    a,b,names,seed,_ = job.pop("batches")
    return run_pipeline(a,b,label=job["key"],descriptions=names,seed=seed,input_fn=None)


def expire(token, stamp):
    with jobs_lock:
        if token in jobs and jobs[token].get("stamp") == stamp:
            jobs.pop(token)


def worker(token, job, reply):
    try:
        if reply is None:
            job["run"] = start_review(job)
            result = job["run"].start()
        else:
            result = job["run"].decide(**reply)
        if not result["done"] and not result.get("findings",{}).get("summary"):
            raise ValueError("No agent findings")
        if not result["done"] and hasattr(job["run"], "session"):
            session = job["run"].session
            rep = session.report
            result["statistics"] = pack(session.ref,session.cur,rep.features,rep.tests,
                {k:[v.auc,v.p_value] for k,v in rep.classifiers.items()},
                rep.timings["total"],session.descriptions,alpha=rep.alpha)
        result["phase"] = "done" if result["done"] else "waiting"
    except Exception as exc:
        app.logger.warning("Agent pipeline failed (%s)", type(exc).__name__)
        message = str(exc).lower()
        reason = ("Quota exceeded. Wait and check Gemini billing or rate limits." if "429" in message or "quota" in message
                  else "Check GOOGLE_API_KEY in app/.env and restart." if "api_key" in message or "api key" in message
                  else "Check Gemini model availability, network and credentials. No valid report was produced.")
        result = dict(phase="failed",reason=reason)
        job.pop("run", None)
    with jobs_lock:
        stamp = time.monotonic()
        job.update(result=result, stamp=stamp)
        timer = Timer(1800, expire, args=(token, stamp))
        timer.daemon = True
        timer.start()


@app.post("/api/agents/<action>")
def agents(action):
    if request.headers.get("X-Analyzer") != "1" or not agent_available():
        abort(403, "Local agents unavailable. Check dependencies and API key.")
    body = request.form.to_dict() if request.form else request.get_json()
    if not isinstance(body, dict):
        abort(400)
    with jobs_lock:
        reply = None
        if action == "start":
            if body.get("key") not in ("mimic","control","pandemic","custom","experiment"):
                abort(400)
            if body["key"]=="custom" and body.get("consent")!="yes":
                abort(403,"Confirm permission before sending aggregate evidence to Gemini.")
            for stale in [k for k,j in jobs.items() if j["result"]["phase"] in ("failed","done")]:
                if len(jobs)>=12:
                    jobs.pop(stale)
            if len(jobs) >= 12:
                abort(429, "Review capacity reached.")
            token = secrets.token_urlsafe(32)
            try:
                job = {"key":body["key"], "batches":batches(body["key"])}
            except (ValueError,TypeError,csv.Error,IndexError):
                abort(400, "Invalid comparison inputs.")
        else:
            token = str(body.get("token"))
            job = jobs.get(token)
            if not job:
                abort(404,"Review expired. Start a fresh analysis.")
            state = job["result"]
            if action == "status":
                return state
            if action == "report" and state["phase"] == "done":
                return dict(report=job["run"].reports[-1])
            if action != "decision" or state["phase"] != "waiting" or body.get("version") != state["version"]:
                abort(409, "Decision unavailable.")
            name, choice = body.get("name"), body.get("choice")
            if not isinstance(name,str) or not name.strip() or len(name)>80 or choice not in ("approve","revise","close"):
                abort(400,"Invalid decision.")
            if choice=="approve" and (state.get("issues") or state.get("status")!="approved_by_reviewer"):
                abort(409,"Unresolved review issues. Revise or close the report.")
            reply = dict(choice="a" if choice=="approve" else "r", name=name,
                         comment="Approved" if choice=="approve" else "Rejected and closed",version=state["version"])
            if choice=="revise":
                if state["version"]!=1:
                    abort(409,"Only one revision is allowed.")
                from drift_analyzer.agents.revision import plan
                try:
                    reply["revision"] = body.get("revision")
                    reply["comment"] = plan(job["run"].session,reply["revision"])
                except ValueError as exc:
                    abort(400,str(exc))
        if any(j["result"]["phase"]=="running" for j in jobs.values()):
            abort(409,"An agent is already working.")
        jobs[token] = job
        job.update(result=dict(phase="running"),stamp=None)
        Thread(target=worker,args=(token,job,reply),daemon=True).start()
        return dict(token=token), 202


if __name__ == "__main__":
    from waitress import serve
    host = os.getenv("DASHBOARD_HOST","127.0.0.1")
    port = int(os.getenv("PORT","8051"))
    print(f"Temporal Drift Analyzer  http://{host}:{port}",flush=True)
    serve(app,host=host,port=port,max_request_body_size=17*1024**2)


