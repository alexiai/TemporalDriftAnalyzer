"""Manual live smoke test. Sends Synthea aggregates to Gemini and consumes quota."""
import sys
import logging
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import dashboard
from drift_analyzer.agents.revision import plan

def main():
    job=dashboard.start_review({"key":"control","batches":dashboard.batches("control")})
    first=job.start()
    print("v1",first["status"],[x["code"] for x in first["issues"]],flush=True)
    spec=dict(kind="feature",target="age_years")
    second=job.decide("r","Smoke test",plan(job.session,spec),1,spec)
    print("v2",second["status"],[x["code"] for x in second["issues"]],second["investigation"]["coverage"],flush=True)
    print("Age mentioned:", "age" in second["findings"]["summary"].lower())
    job.decide("r","Smoke test","End demonstration",2)
    assert "Revision evidence" in job.reports[-1]

if __name__=="__main__":
    logging.disable(logging.CRITICAL)
    try:
        main()
    except Exception as e:
        print(type(e).__name__,[k for k in ("429","400","403","404","API_KEY_INVALID","quota","timeout","network","503","NOT_FOUND","PERMISSION_DENIED","RESOURCE_EXHAUSTED") if k in str(e)])
        sys.exit(1)

