"""Off-timing routing attribution only; never supplies reference values to inference."""
from pathlib import Path
from analyze_runtime import BASE,load,read,ranks,save,write
def select(rows,score):
 released=[r for r in rows if not r['initial_alarm']];sr=ranks([score[r['path']] for r in released]);dr=ranks([-r['center_brightness'] for r in released]);priority={r['path']:.75*a+.25*b for r,a,b in zip(released,sr,dr)};return set(sorted(priority,key=lambda p:(-priority[p],p))[:40])
def main():
 reports=[]
 for fold in range(3):
  rows=load(BASE/f'runs/fold{fold}_B_repeat1/predictions.json');frozen={r['img_path']:float(r['score']) for r in read(BASE/f'initial224_fold{fold}.csv')};actual={r['path']:r['initial_score'] for r in rows};target={r['path'] for r in read(BASE/'reference_paired.csv') if int(r['fold'])==fold and r['score75_dark25_pick']=='True'};a=select(rows,actual);b=select(rows,frozen)
  reports.append({'fold':fold,'actual_gpu_score_route_diff_images':len(a^target),'frozen_score_same_actual_gray_route_diff_images':len(b^target),'paths_exchanged_due_to_initial_score_ranks':sorted(a^b),'off_timing_only':True})
 save(BASE/'analysis/route_drift_probe.json',reports);print('ROUTE_DRIFT_DIAGNOSTIC',reports,flush=True)
if __name__=='__main__':main()
