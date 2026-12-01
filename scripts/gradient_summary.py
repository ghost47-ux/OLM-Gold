import json,glob,statistics,os
roots={
"gauss_old_seed7":"artifacts/multitask_corrected/runs/gauss_ref_corrected-20261201T114135Z",
"gauss_resume_seed7":"artifacts/multitask_corrected/runs/gauss_ref_resume-20261201T120913Z",
"struct_old_seed7":"artifacts/multitask_corrected/runs/struct4_corrected-20261201T114148Z",
"struct_resume_seed7":"artifacts/multitask_corrected/runs/struct4_resume-20261201T120914Z",
"struct_floor_seed7":"artifacts/multitask_corrected/runs/struct4_floor_resume-20261201T121627Z",
"gauss_seed11":"artifacts/multitask_corrected/runs/gauss_ref_seed11-20261201T122759Z",
"struct_seed11":"artifacts/multitask_corrected/runs/struct4_seed11_floor-20261201T123110Z",
}
for k,root in roots.items():
 p=os.path.join(root,"batches.jsonl")
 if not os.path.exists(p): print(k,"missing"); continue
 rows=[json.loads(x) for x in open(p)]
 g=[r["raw_grad_norm"] for r in rows if "raw_grad_norm" in r]
 u=[r.get("update_norm") for r in rows if r.get("update_norm") is not None]
 clip=[r["clip_ratio"] for r in rows if "clip_ratio" in r]
 print(k,"steps",len(rows),"grad_mean",round(sum(g)/len(g),3),"grad_max",round(max(g),3),"clip_mean",round(sum(clip)/len(clip),3),"clip_max",round(max(clip),3),"update_mean",round(sum(u)/len(u),4) if u else None,"update_max",round(max(u),3) if u else None)
