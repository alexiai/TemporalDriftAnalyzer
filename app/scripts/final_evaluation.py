"""Reproduce the local component audit. No network calls. Run from app/."""
import sys, time, json, os, platform, subprocess, ctypes
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import dashboard as db
from drift_analyzer.agents.session import Session, run_core_analysis
from drift_analyzer.agents.revision import investigate
from drift_analyzer.agents.runlog import RunLog
from drift_analyzer.schema import infer_schema

def resources():
    if os.name!="nt":
        return {}
    # PROCESS_MEMORY_COUNTERS and MEMORYSTATUSEX
    from ctypes import wintypes as w
    class Counters(ctypes.Structure):
        _fields_=[("cb",w.DWORD),("faults",w.DWORD),("peak",ctypes.c_size_t),("rest",ctypes.c_size_t*7)]
    c=Counters()
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1),ctypes.byref(c),ctypes.sizeof(c)):
        raise ctypes.WinError()
    mem=(ctypes.c_ulonglong*8)()
    mem[0]=ctypes.sizeof(mem)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    return dict(peak_MiB=round(c.peak/2**20,1),ram_GiB=round(mem[1]/2**30,1))

def audit(key):
    a,b,names,seed,_=db.batches(key)
    session=Session(a,b,infer_schema(a),names,seed)
    summary=run_core_analysis(session)
    row=dict(key=key,summary=summary,times=session.report.timings,**resources(),routes=[])
    if key=="mimic":
        row["shares"]=db.pd.concat([x.admission_type.value_counts() for x in (a,b)],axis=1,keys=["R","C"]).fillna(0).to_dict()
    tests={"mimic":[("H6","subgroup","age_band"),("H1","threshold","bonferroni")],
           "control":[("H3","feature","age_years")],
           "pandemic":[("H4","dependency","dx_840539006"),("H5","subgroup","age_band"),("H2","threshold","bonferroni")]}
    for label,kind,target in tests[key]:
        start=time.perf_counter()
        _,evidence=investigate(session,dict(kind=kind,target=target),summary,RunLog(label,None))
        row["routes"].append(dict(id=label,seconds=time.perf_counter()-start,**evidence))
    return row

if __name__=="__main__":
    if len(sys.argv)>1:
        print(json.dumps(audit(sys.argv[1]),allow_nan=False))
    else:
        results=dict(cpu=platform.processor(),system=platform.system(),logical=os.cpu_count(),python=platform.python_version(),runs=[])
        for key in ["mimic","control","pandemic"]:
            row=json.loads(subprocess.check_output([sys.executable,__file__,key]))
            results["runs"].append(row)
            print(key,row["times"],row.get("peak_MiB"),flush=True)
        Path("results/final_evaluation.json").write_text(json.dumps(results,indent=2),encoding="utf8")

