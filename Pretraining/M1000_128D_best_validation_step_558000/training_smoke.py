"""Check restored training state with a disposable synthetic CPU update."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import torch
from downstream import verify_export
from m1000.training import build,step_batch,recover,equal_state,load_checkpoint
from m1000.fingerprint import fingerprint
import m1000.training as training_module
ROOT=Path(__file__).resolve().parent
verify_export()
meta=json.loads((ROOT/"training/resume.json").read_text());c=json.loads((ROOT/"config.json").read_text())
source,_=load_checkpoint(ROOT/meta["source"],meta["source_signature"])
assert source["step"]==558000
# Adapt only this disposable test copy to CPU; bundled GPU state stays intact.
saved=deepcopy(source);saved["recovery_state"]["cuda"]=[]
m,o,order,masks=build(c,saved,"cpu")
assert equal_state(source["training_state_dict"],m.state_dict())
assert equal_state(source["optimizer_state_dict"],o.state_dict())
order.next()
with np.load(ROOT/"reference/synthetic_check.npz") as f:batch=f["input_standardized"]
metrics=step_batch(m,o,batch,masks)
values=dict(training_state_dict=fingerprint(m.state_dict()),optimizer_state_dict=fingerprint(o.state_dict()),
            recovery_state=fingerprint(recover(order,masks)),metrics=metrics)
expected=json.loads((ROOT/"reference/training_check.json").read_text())
assert values==expected,(values,expected)
print(json.dumps(dict(passed=True,restored_model_and_optimizer=True,source_step=558000,synthetic_batch_size=2,
                     synthetic_update_model_optimizer_rng_sampler_parity=True,cpu_test_only_gpu_rng_omitted=True,
                     training_module_path=str(Path(training_module.__file__).resolve()))))
