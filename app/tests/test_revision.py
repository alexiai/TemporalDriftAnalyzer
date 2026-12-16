import pytest
from dashboard import MIMIC_NAMES, batches
from drift_analyzer.agents.graph import run_pipeline
from drift_analyzer.agents.revision import plan
from drift_analyzer.agents.schemas import ReviewResult
from drift_analyzer.agents.session import Session, run_core_analysis
from drift_analyzer.agents.validator import baseline_findings
from drift_analyzer.schema import infer_schema
from stub_llm import StubLLM, ai


@pytest.mark.parametrize("kind,target", [
    ("threshold","strict"), ("feature","admission_type"), ("dependency","age_years"),
    ("subgroup","gender"), ("interpretation","limits")])
def test_revision_routes(kind, target):
    a,b,*_ = batches("mimic")
    s=Session(a,b,infer_schema(a),MIMIC_NAMES)
    run_core_analysis(s)
    f=baseline_findings(s).model_dump()
    if kind=="threshold":
        s.alpha=.01
        run_core_analysis(s)
    updated=baseline_findings(s).model_dump()
    updated["summary"]+=" Input drift alone cannot establish predictive accuracy loss."
    def turns(f):
        return [ai(("subgroup_drift",{"column":"age_band"}),("subgroup_drift",{"column":"gender"})),
                ai(("submit_findings",{"findings":f}))]
    model=StubLLM(turns(f)+turns(updated),[ReviewResult(decision="approve",feedback="ok")]*2)
    job=run_pipeline(a,b,label="mimic",descriptions=MIMIC_NAMES,input_fn=None,llm=model)
    assert job.start()["version"]==1
    with pytest.raises(ValueError):
        plan(job.session,{"kind":"feature","target":"patient_id"})
    revision={"kind":kind,"target":target}
    state=job.decide("r","Ana",plan(job.session,revision),1,revision)
    audit=state["investigation"]
    assert state["version"]==2 and audit["target"]==target
    assert state["alpha"]==(.01 if kind=="threshold" else .05)
    if kind=="subgroup":
        assert audit["coverage"]=="Insufficient data"
    assert audit["instruction"] in model.review_inputs[-1][-1].content
    assert job.decide("a","Ana","Approved",2)["done"]
    assert audit["instruction"] in job.reports[-1]

