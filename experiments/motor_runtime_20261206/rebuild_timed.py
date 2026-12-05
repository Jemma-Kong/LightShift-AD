"""Time an independent CPU reconstruction of the unmodified supplied crop head."""
from pathlib import Path
import json,time
start=time.perf_counter()
import torch
import run_crops
imported=time.perf_counter();torch.set_num_threads(4)
BASE=Path(__file__).resolve().parent
run_crops.run(BASE.parent/'motor_unsup_20261205',BASE/'crop_rebuild_timed','cpu')
finished=time.perf_counter()
(BASE/'crop_rebuild_timing.json').write_text(json.dumps({'device':'cpu','threads':4,'module_import_seconds':imported-start,'rebuild_function_seconds':finished-imported,'total_in_script_seconds':finished-start,'scope':'Exact received run_crops.run: load frozen ImageNet model, generate both training crop scales, fit shared logistic heads, inner validation thresholds and held references. Separate from GPU inference timing.','cache_state':'OS filesystem cache not flushed; earlier untimed correctness reconstruction retained separately.'},indent=2)+'\n',encoding='utf-8')
print('TIMED_CPU_REBUILD_COMPLETE',finished-start,flush=True)
