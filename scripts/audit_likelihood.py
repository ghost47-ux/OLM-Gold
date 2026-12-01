import math, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from pathlib import Path
from olm.multitask.config import MultiTaskConfig, config_from_checkpoint
from olm.multitask.data import load_multitask_data
from olm.multitask.model import build_multitask_model, sequence_log_prob
from olm.multitask.scoring import (COMMON_ZERO_EPS, common_candle_nll_values,
    price_space_nll_values, _gaussian_conditional, _normal_logpdf, _inv_softplus_scalar)
from olm.models.structured_head import _hurdle_log_prob

def prices_from_coords(m, pc):
    g,b,a_u,a_d=m
    u=F.softplus(a_u)-1e-8; d=F.softplus(a_d)-1e-8
    o=pc*torch.exp(g); c=o*torch.exp(b)
    top=torch.maximum(o,c); bot=torch.minimum(o,c)
    return torch.stack([o,c,top*torch.exp(u),bot*torch.exp(-d)],-1)

base=MultiTaskConfig(out_root="artifacts/multitask_corrected",threads=6); data=load_multitask_data(base)
for name in ["gauss_ref_seed11-20261201T122759Z/checkpoints/best.pt","final_s4w4_seed17-20261201T145910Z/checkpoints/best.pt"]:
    p=Path("artifacts/multitask_corrected/runs")/name; payload=torch.load(p,map_location="cpu",weights_only=False); cfg=config_from_checkpoint(payload,base); model=build_multitask_model(cfg,data.meta["temporal_dim"]); model.load_state_dict(payload["model_state"]); model.eval(); print("\n",name.split("/")[0])
    task="m5"; batch=next(iter(DataLoader(data.validation_partitions(task)["selection"],batch_size=32,shuffle=False))); out=model.forward_task(batch,task); norm=data.normalizer_for(task); std=torch.as_tensor(norm.std); mean=torch.as_tensor(norm.mean); z=batch["target"]; raw=z*std+mean; mask=batch["target_mask"].reshape(z.shape[:2]); prices=batch["target_prices"]
    idx=torch.nonzero(mask.reshape(-1))[0].item(); print("index",idx); flat=out._flattened() if hasattr(out,"log_prob_candle") else None
    row=raw.reshape(-1,4)[idx]; pc=torch.as_tensor(batch["target_prev_close"].reshape(-1)[idx])
    if flat is not None:
        rowf=row.float(); g,b=rowf[0],rowf[1]; u=F.softplus(rowf[2])-1e-8; dd=F.softplus(rowf[3])-1e-8
        lu_all,sh_all,ra_all=flat._u_params(raw.reshape(-1,4)[:,0].float(),raw.reshape(-1,4)[:,1].float()); ld_all,shd_all,rad_all=flat._d_params(raw.reshape(-1,4)[:,0].float(),raw.reshape(-1,4)[:,1].float(),F.softplus(raw.reshape(-1,4)[:,2].float())-1e-8); lpu,sh,ra=lu_all[idx:idx+1],sh_all[idx:idx+1],ra_all[idx:idx+1]; lpd,shd,rad=ld_all[idx:idx+1],shd_all[idx:idx+1],rad_all[idx:idx+1]
        grid=torch.logspace(math.log10(COMMON_ZERO_EPS),math.log10(1.0),20001); lu=_hurdle_log_prob(grid,lpu[0],sh[0],ra[0]); ld=_hurdle_log_prob(grid,lpd[0],shd[0],rad[0])
        p0u=torch.softmax(lpu,-1)[0,0]; p0d=torch.softmax(lpd,-1)[0,0]; print('structured p0',float(p0u),float(p0d))
        massu=float(p0u)+float(torch.trapz(torch.exp(lu),grid)); massd=float(p0d)+float(torch.trapz(torch.exp(ld),grid)); print("structured marginal masses",massu,massd,"p0",float(p0u),float(p0d))
    else:
        w=torch.softmax(out.logits.reshape(-1,4),-1)[idx]; loc=out.loc.reshape(-1,4,4)[idx]*std.view(1,4)+mean.view(1,4); tril=out.scale_tril.reshape(-1,4,4,4)[idx]*std.view(1,4,1)
        lw,mu,sd,_=_gaussian_conditional(w.unsqueeze(0),loc.unsqueeze(0),tril.unsqueeze(0),row[:2].unsqueeze(0),[0,1],[2]); ae=_inv_softplus_scalar(COMMON_ZERO_EPS); p0=float((torch.softmax(lw,-1)*0.5*(1+torch.erf((ae-mu[...,0])/sd[...,0]/math.sqrt(2)))).sum())
        grid=torch.logspace(math.log10(COMMON_ZERO_EPS),math.log10(1.0),20001); a=torch.log(torch.expm1(grid.clamp_min(1e-12))); lp=torch.logsumexp(lw[:,None,:]+_normal_logpdf(a[None,:,None,None],mu[:,None,:,:],sd[:,None,:,:])[...,0],-1)-F.logsigmoid(a)[None,:]
        mass=float(p0)+float(torch.trapz(torch.exp(lp),grid)); print("gaussian u mass",mass,"p0",p0)
    mm=row.detach().clone().requires_grad_(True); f=lambda x: prices_from_coords(x,pc); J=torch.autograd.functional.jacobian(f,mm); det=abs(float(torch.linalg.det(J))); pp=prices.reshape(-1,4)[idx]; sig=float(F.sigmoid(row[2])*F.sigmoid(row[3])); print("pc",float(pc),"prices",[round(float(v),4) for v in pp],"det",det,"expected_model",float(pp.prod())*sig,"expected_coord",float(pp.prod()))
    pv=float(price_space_nll_values(out,z,prices,norm).reshape(-1)[idx])
    if flat is not None:
        positive=raw.reshape(-1,4).clone().float(); positive[:,2:4]=F.softplus(positive[:,2:4])-1e-8; expected=float(-out.log_prob_candle(positive).reshape(-1)[idx]+torch.log(pp).sum()); cm=float(common_candle_nll_values(out,z,norm).reshape(-1)[idx]); print("price nll",pv,"expected",expected,"common",cm)
    else:
        fl=out._flattened(); from olm.models.probability_head import MixtureOutput; one=MixtureOutput(fl.logits[idx:idx+1],fl.loc[idx:idx+1],fl.scale_tril[idx:idx+1],fl.family,fl.df[idx:idx+1] if fl.df is not None else None); lpz=float(one.log_prob(z.reshape(-1,4)[idx:idx+1])); print('DBG lpz',lpz,'logprices',float(torch.log(pp).sum()),'logsig',float(F.logsigmoid(row[2:4]).sum()),'logstd',float(torch.log(std).sum())); expected=-lpz+float(torch.log(pp).sum())+float(F.logsigmoid(row[2:4]).sum())+float(torch.log(std).sum()); cm=float(common_candle_nll_values(out,z,norm).reshape(-1)[idx]); print("price nll",pv,"expected",expected,"common",cm)