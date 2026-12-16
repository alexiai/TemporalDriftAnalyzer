"""Optional H7 repeat on synthetic control. Uses Gemini quota. No API credentials in output."""
import sys, time, logging, json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import dashboard
from drift_analyzer.agents.revision import plan

def main():
    job=dashboard.start_review({"key":"control","batches":dashboard.batches("control")})
    data=[]
    for version in [1,2]:
        start=time.perf_counter()
        if version==1:
            state=job.start()
        else:
            spec=dict(kind="interpretation",target="plain")
            state=job.decide("r","Scripted demonstration",plan(job.session,spec),1,spec)
        elapsed=time.perf_counter()-start
        metrics=job.graph.get_state(job.config).values
        data.append(dict(version=version,seconds=elapsed,verdict=state["findings"]["verdict"],
                         summary=state["findings"]["summary"],status=state["status"],
                         issues=[i["code"] for i in state["issues"]],
                         **{k:metrics[k] for k in ("llm_calls","tokens_in","tokens_out","tool_calls_used")}))
        print(version,elapsed,state["status"],flush=True)
    Path("results/final_revision.json").write_text(json.dumps(data,indent=2),encoding="utf8")

if __name__=="__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Exception as exc:
        print(type(exc).__name__)
        sys.exit(1)
