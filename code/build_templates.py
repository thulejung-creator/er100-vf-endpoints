"""Build anonymous template arrays from the two released Indiana CSV files."""
import csv
import hashlib
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
def read(path, digest):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, "Input version mismatch"
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def main(directory):
    people = read(directory/"Master_Subject_List(Master Subject List).csv",
                  "5285a5ac800f5c6b353ef092f22995ab5f8b18a13e5b770b43e31de728120688")
    tests = read(directory/"Visual_Fields(HFA 24-2).csv",
                 "640edce10babbf6ce8bc5bc176294ddba7ffd5c8924baf6d01333c17d08a651c")
    pwg = {r["ID number"] for r in people if r["Client Type"].strip()=="PWG"}
    sites = [i for i in range(1,55) if i not in (26,35)]
    assert [i for i in range(1,55) if "TD"+str(i) not in tests[0]] == [26,35]
    groups = defaultdict(list)
    for r in tests:
        id_ = r["Glaucoma Database::ID number"]
        if id_ not in pwg or r["Eye"] not in ("OD","OS"): continue
        if r["Type of test"] not in {"SS-24-2 Thr","SITA Standard","SS-24-2 Thr OCR TOOL","SS-24-2 Thr Manually input","SITA Standard_OCR TOOL"}: continue
        try:
            s=np.array([float(r["L"+str(i)]) for i in sites])
            td=np.array([float(r["TD"+str(i)]) for i in sites])
            day=int(r["StudyStartDAYS"])
        except ValueError: continue
        # Treat the export's -2 only when paired TD also indicates a deep
        # defect. This is a documented modeling convention for the 0-dB floor.
        if np.any((s==-2)&(td>-15)): continue
        s=np.where(s==-2,0,s)
        normal=s-td
        if np.all((s>=0)&(s<=50)&(normal>=15)&(normal<=40)):
            groups[id_,r["Eye"]].append((day,s,normal))
    best={}
    for (id_,eye),visits in sorted(groups.items()):
        daily=[]
        for day in sorted({v[0] for v in visits}):
            same=[v for v in visits if v[0]==day]
            daily.append((day,np.mean([v[1] for v in same],0),np.mean([v[2] for v in same],0)))
        for first,(day,_,_) in enumerate(daily):
            block=[v for v in daily[first:] if v[0]-day<=112]
            if len(block)>=2 and len(block)>best.get(id_,(0,))[0]:
                best[id_]=(len(block),np.mean([v[1] for v in block],0),np.mean([v[2] for v in block],0))
    assert best
    n,s,norm=zip(*best.values())
    np.savez_compressed(ROOT/"templates.npz",s=s,norm=norm,days=n)
    print("Independent PWG templates",len(n),"distinct visit days",min(n),max(n))
if __name__=="__main__": main(Path(sys.argv[1]))

