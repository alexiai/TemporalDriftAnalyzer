from io import BytesIO

import pytest

from dashboard import app, DATA

client = app.test_client()
headers = {"X-Analyzer":"1"}


@pytest.mark.parametrize("key,expected,sizes", [
    ("control",0,[3342,3337]), ("pandemic",45,[2506,6974])])
def test_reproduction(key,expected,sizes):
    archive = client.get("/api/example/"+key).get_json()
    live = client.post("/api/run",data=dict(key=key),headers=headers).get_json()
    for data in (archive,live):
        assert len(data["features"]) == 63
        assert data["sizes"] == sizes
        assert sum(f["drift_holm"] for f in data["features"]) == expected
        assert all(sum(f["bins"][0]) == round(sizes[0]*(1-f["missing_ref"])) for f in data["features"])
    assert live["models"]["hgb"][0] == pytest.approx(archive["models"]["hgb"][0],abs=.01)


def test_profiles():
    def file(name):
        return BytesIO((DATA/name).read_bytes()), name
    data = dict(key="custom",reference=file("W1_2019_summer.csv"),current=file("W2_2019_autumn.csv"))
    response = client.post("/api/run",data=data,headers=headers)
    assert response.status_code == 200
    assert response.json["sizes"] == [3342,3337]


def test_invalid():
    assert client.post("/api/run",data=dict(key="control")).status_code == 403
    assert client.get("/api/example/unknown").status_code == 404
    assert client.post("/api/run",data=dict(key="custom",reference=(BytesIO(b"id,x"),"x.csv")),headers=headers).status_code == 400


@pytest.mark.parametrize("shift,n", [("none",0),("mixed",3),("dependency",1)])
def test_injection(shift,n):
    data = dict(key="experiment",shift=shift,n=250,level=4,seed=7)
    response = client.post("/api/run",data=data,headers=headers)
    assert len(response.json["log"]) == n



def test_mimic():
    cached = client.get("/api/example/mimic").get_json()
    live = client.post("/api/run",data=dict(key="mimic"),headers=headers).get_json()
    assert cached["sizes"] == live["sizes"] == [43,57]
    assert len(live["features"]) == 9
    assert [r["feature"] for r in live["features"] if r["drift_holm"]] == ["admission_type"]
    assert cached["models"] == live["models"]
    assert "ODbL" in cached["provenance"]
    for row in live["features"]:
        assert row["feature"] not in {"subject_id","hadm_id","anchor_year_group","patient_id"}
        assert [sum(values) for values in row["bins"]] == [43,57]
        if row["kind"]=="numeric":
            assert len(row["quantiles"][0]) == 21


@pytest.mark.parametrize("key,expected", [("mimic",0),("pandemic",45)])
def test_strict(key, expected):
    original = client.get("/api/example/"+key).json
    rerun = client.post("/api/run",data=dict(key=key,revision="2"),headers=headers).json
    assert original["sizes"] == rerun["sizes"]
    assert original["alpha"] == .05 and rerun["alpha"] == .0125
    assert sum(f["drift_holm"] for f in original["features"]) == (1 if key=="mimic" else 45)
    assert sum(f["drift_holm"] for f in rerun["features"]) == expected
    if key=="mimic":
        assert all(p>=.0125 for auc,p in rerun["models"].values())


def test_api_review(monkeypatch):
    import dashboard
    from time import sleep
    class Fake:
        reports=["history"]
        def start(self):
            return dict(version=1,done=False,findings={"summary":"ok"},status="approved_by_reviewer")
        def decide(self,**reply):
            return dict(version=1,done=True)
    monkeypatch.setattr(dashboard,"agent_available",lambda:True)
    monkeypatch.setattr(dashboard,"start_review",lambda key:Fake())
    def post(path,**kw):
        return client.post("/api/agents/"+path,json=kw,headers=headers)
    assert post("start",key="custom").status_code==403
    token=post("start",key="control").json["token"]
    def wait():
        for _ in range(100):
            phase=post("status",token=token).json["phase"]
            if phase!="running":
                return phase
            sleep(.01)
    assert wait()=="waiting"
    assert post("decision",token=token,name="A",version=1,choice="r",comment="").status_code==400
    assert post("decision",token=token,name="A",version=1,choice="approve").status_code==202
    assert wait()=="done"
    assert post("report",token=token).json["report"]=="history"
    assert post("status",token="unknown").status_code==404
