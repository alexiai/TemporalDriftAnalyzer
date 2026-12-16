"""Build the derived ODbL database from MIMIC-IV Demo 2.2 hosp/*.csv.gz."""
from pathlib import Path
import sys
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data/processed/mimic"


def build(folder):
    def read(name):
        path = folder / (name + ".csv.gz")
        return pd.read_csv(path if path.exists() else folder / ("tda-" + name + ".gz"),low_memory=False)

    patients = read("patients")
    adm = read("admissions").sort_values(["admittime","hadm_id"]).drop_duplicates("subject_id")
    index = adm.merge(patients,on="subject_id",validate="one_to_one").set_index("hadm_id")
    assert len(index)==100
    profiles = pd.DataFrame(index=index.index)
    profiles["age_years"] = index.anchor_age
    profiles["gender"] = index.gender
    profiles["insurance"] = index.insurance
    profiles["admission_type"] = index.admission_type
    profiles["n_emergency"] = index.edregtime.notna().astype(int)
    profiles["inpatient_days"] = ((pd.to_datetime(index.dischtime)-pd.to_datetime(index.admittime))
                                  .dt.total_seconds()/86400).round(2)
    profiles["n_procedures"] = read("procedures_icd").groupby("hadm_id").size().reindex(index.index,fill_value=0)
    rx = read("prescriptions").groupby("hadm_id")
    profiles["prescription_rows"] = rx.size().reindex(index.index,fill_value=0)
    profiles["drug_names"] = rx.drug.nunique().reindex(index.index,fill_value=0)
    OUT.mkdir(exist_ok=True,parents=True)
    for group,frame in profiles.groupby(index.anchor_year_group):
        print(group, len(frame))
        frame.sample(frac=1,random_state=7).to_csv(OUT/(group[:4]+".csv"),index=False)


if __name__=="__main__":
    build(Path(sys.argv[1]))
