"""Numerical export from handoff 008. Empty per-frame relative errors denote zero observed intensity."""
import numpy as np
from scipy import fft
from common import arrhash, check, count_fft, save, table
from engine import CFG
import physics


def render(out,m,amplitude,phase,complex_rms,phase_rms,amp_sd,predicted,difference):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with plt.rc_context({"font.size":9,"figure.facecolor":"white"}):
        fig,axes=plt.subplots(2,3,figsize=(10.4,6.5),layout="constrained")
        panels=[
            (np.ma.masked_where(~m.mask,amplitude[0]),"Amplitude · start 1","viridis","transmission",0,None),
            (np.ma.masked_where(~m.mask,phase[0]),"Phase · start 1","twilight","rad",-np.pi,np.pi),
            (m.mask,"Illumination mask","Greys","included",0,1),
            (np.ma.masked_where(~m.mask,amp_sd),"Amplitude SD","magma","transmission",0,None),
            (np.ma.masked_where(~m.mask,phase_rms),"Aligned phase RMS","magma","rad",0,None),
            (np.ma.masked_where(~m.mask,complex_rms),"Aligned complex RMS","magma","field units",0,None)]
        for ax,(a,title,cmap,label,lo,hi) in zip(axes.flat,panels,strict=True):
            colors=plt.get_cmap(cmap).with_extremes(bad="#dddddd")
            im=ax.imshow(a,cmap=colors,vmin=lo,vmax=hi,interpolation="nearest")
            ax.set(title=title,xlabel="x (px)",ylabel="y (px)")
            cb=fig.colorbar(im,ax=ax,shrink=.82)
            cb.set_label(label)
            if title.endswith("mask"):
                cb.set_ticks([0,1])
        fig.savefig(out/"reconstruction.png",dpi=165,bbox_inches="tight",pad_inches=.16)
        plt.close(fig)
        def tile(a):
            return a.reshape(6,6,24,24).transpose(0,2,1,3).reshape(144,144)
        obs=np.log1p(m.intensity)
        pred=np.log1p(predicted[0])
        top=max(float(obs.max()),float(pred.max()))
        lim=max(float(np.max(abs(difference[0]))),1e-12)
        fig,axes=plt.subplots(1,3,figsize=(12.0,4.8),layout="constrained")
        for ax,(a,title,cmap,lo,hi,label) in zip(axes,
            [(obs,"Recorded counts","viridis",0,top,"ln(1 + counts)"),
             (pred,"Final-field prediction","viridis",0,top,"ln(1 + counts)"),
             (difference[0],"Prediction minus recorded","RdBu_r",-lim,lim,"counts")],strict=True):
            im=ax.imshow(tile(a),cmap=cmap,vmin=lo,vmax=hi,interpolation="nearest")
            ax.set(title=title,xlabel="scan x (px)",ylabel="scan y (px)",
                   xticks=np.arange(6)*24+11.5,xticklabels=range(0,41,8),yticks=np.arange(6)*24+11.5,yticklabels=range(0,41,8))
            for cut in range(24,144,24):
                ax.axvline(cut-.5,color="white",lw=.35)
                ax.axhline(cut-.5,color="white",lw=.35)
            fig.colorbar(im,ax=ax,orientation="horizontal",shrink=.86,label=label)
        fig.savefig(out/"diffraction_36_frames.png",dpi=165,bbox_inches="tight",pad_inches=.16)
        plt.close(fig)


def export(out,m,fields,records,input_sha):
    """Final-field predictions, public residuals and gauge-invariant inter-start diagnostics."""
    out.mkdir(parents=True,exist_ok=True)
    check(not any(out.iterdir()),"Use an empty output directory")
    check(len(fields)==3 and all(r["status"]=="ok" for r in records),"Fixed-case solver failure")
    fields=np.stack(fields)
    anchor=fields[0][m.mask].astype(np.complex128)
    offsets=np.array([float(np.angle(np.vdot(x[m.mask].astype(np.complex128),anchor))) for x in fields])
    offsets[0]=0.
    aligned=fields.astype(np.complex128)*np.exp(1j*offsets[:,None,None])
    complex_rms=np.sqrt(np.mean(abs(aligned-aligned.mean(axis=0))**2,axis=0))
    phase=np.angle(fields)
    amplitude=abs(fields)
    phase_mean=np.angle(np.exp(1j*np.angle(aligned)).mean(axis=0))
    phase_rms=np.sqrt(np.mean(np.angle(aligned*np.exp(-1j*phase_mean))**2,axis=0))
    amp_sd=np.std(amplitude.astype(float),axis=0)
    with count_fft(fft) as ops:
        predicted=np.stack([physics.predict(m,x) for x in fields])
    check(ops=={"forward":108,"adjoint":0},"Unexpected final prediction count")
    difference=predicted.astype(float)-m.intensity.astype(float)[None,...]
    np.savez_compressed(out/"arrays.npz",initializations=CFG["initializations"],field=fields,amplitude=amplitude,phase=phase,
        probe=m.probe,positions=m.positions,mask=m.mask,illumination=m.illumination,measured=m.intensity,
        predicted=predicted,predicted_minus_measured=difference,aligned_field=aligned,alignment_phase_rad=offsets,
        complex_rms=complex_rms,phase_rms_rad=phase_rms,amplitude_sd=amp_sd)
    frame_rows,trace_rows=[],[]
    for j,rec in enumerate(records):
        for t,res in enumerate(rec["preupdate_amplitude_residual"],1):
            trace_rows.append(dict(init=rec["init"],sweep=t,update="sequential_rpie" if t<=12 else "batch_accelerated",
                                   preupdate_amplitude_residual=res,forward_frames=36,adjoint_frames=36))
        for k,(y,x) in enumerate(m.positions):
            denominator=np.linalg.norm(m.intensity[k].astype(float))
            frame_rows.append(dict(init=rec["init"],frame=k,scan_y=int(y),scan_x=int(x),
                measured_sum=float(m.intensity[k].sum(dtype=float)),predicted_sum=float(predicted[j,k].sum(dtype=float)),
                intensity_rel=float(np.linalg.norm(difference[j,k])/denominator) if denominator else None))
    table(out/"per_sweep.csv",trace_rows)
    table(out/"per_frame.csv",frame_rows)
    summary=dict(input_sha256=input_sha,method="R_to_A_12",config=CFG["models"]["R_to_A_12"],
        initializations=CFG["initializations"],estimate_hashes=[arrhash(x) for x in fields],
        field_shape=list(fields.shape),intensity_shape=list(predicted.shape),mask_pixels=int(m.mask.sum()),
        intensity_rel=[float(np.linalg.norm(err)/np.linalg.norm(m.intensity.astype(float))) for err in difference],
        alignment_phase_rad=offsets.tolist(),phase_rms_over_mask_rad=float(np.sqrt(np.mean(phase_rms[m.mask]**2))),
        complex_rms_over_mask=float(np.sqrt(np.mean(complex_rms[m.mask]**2))),final_prediction_fft=ops)
    save(out/"diagnostics.json",summary)
    render(out,m,amplitude,phase,complex_rms,phase_rms,amp_sd,predicted,difference)
    return summary
