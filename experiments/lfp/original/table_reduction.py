"""Original table reductions. Their historical project dependencies are described in docs/reproduce.md."""

def snapshot_table():
    sealed=read(OUT/'selection_seal.json')
    rows=[];data={}
    for stage,file in [('support','reload_seal.json'),('evaluation','evaluation/complete.json')]:
        results=read(OUT/file)['results']
        for r in sealed['rows']:
            val=read(OUT/results[r['id']]['result'])
            for dom,metrics in val['metrics'].items():
                name={'T_original':'Q_seen','H_new_original':'TP1_proxy'}.get(dom,dom)
                if name=='Q_seen':data[r['id']]=metrics
                row=dict(base=r['base'],method=r['name'],role=r['role'],domain=name,uid=r['uid'])
                row.update({k:v for k,v in metrics.items() if not isinstance(v,(list,dict))})
                row.update({k:json.dumps(v) for k,v in metrics.items() if isinstance(v,list)})
                rows.append(row)
    table(TAB/'all_selected_domains.csv',rows)
    detail={(r['base'],r['method'],r['domain']):r for r in rows}
    movement=[]
    for r in sealed['rows']:
        b=r['base'];method=r['name']
        rec=dict(base=b,method=method,role=r['role'])
        for domain in (*ORIG,'Q_seen'):
            val=detail[b,method,domain];zero=detail[b,'zero',domain];mean=detail[b,'mean_map',domain]
            for k in ('E_profile','E_contrast','signed_contrast_ratio','boundary_penalized_px','predicted_amp_TV'):
                rec[domain+'_'+k]=val[k]
                rec[domain+'_minus_zero_'+k]=val[k]-zero[k]
                rec[domain+'_minus_mean_map_'+k]=val[k]-mean[k]
        movement.append(rec)
    table(TAB/'support_to_query.csv',movement)
    return sealed,data,rows


def summarize(data,rows):
    paired=[];mt=[];against=[]
    for b in BASES:
        for i in (1,2,3):
            x=data[b+f'/M0_{i}'];y=data[b+f'/M2_{i}']
            row=dict(base=b,trajectory=i)
            for field in METRICS:
                row.update({'M0_'+field:x[field],'M2_'+field:y[field],'delta_'+field:y[field]-x[field]})
            paired.append(row)
        for method in ('zero','constant','mean_map','smooth2','calib2','calib2_diagnostic','u89_diagnostic','Adam','rule','M0','M2'):
            keys=[b+'/'+method+'_'+str(i) for i in (1,2,3)] if method in ('M0','M2') else [b+'/'+method]
            if not all(k in data for k in keys):continue
            vs=[data[k] for k in keys]
            row=dict(base=b,method=method,trajectories=len(keys))
            for field in (*METRICS,'boundary_reference','boundary_offset_detected','reference_contrast_rad','pred_abs_contrast_rad'):
                values=[v[field] for v in vs if v[field] is not None]
                row[field]=float(np.mean(values)) if values else None
                if len(values)>1:row[field+'_sample_sd']=float(np.std(values,ddof=1))
            mt.append(row)
        for arm in ('M0','M2'):
            for i in (1,2,3):
                for other in ('zero','rule','Adam','calib2','mean_map','smooth2'):
                    v=data[b+f'/{arm}_{i}'];ref=data[b+'/'+other]
                    against.append(dict(base=b,arm=arm,rep=i,comparator=other,**{k:v[k]-ref[k] for k in METRICS}))
    table(TAB/'memory_pairs.csv',paired);table(TAB/'query_summary.csv',mt);table(TAB/'controllers_vs_controls.csv',against)
    rel=[]
    for r in rows:
        if r['domain'] not in ('D_seen_original','H_seen_original','TP1_proxy'):continue
        ref=next(s for s in rows if s['base']==r['base'] and s['method']=='zero' and s['domain']==r['domain'])
        rel.append(dict(base=r['base'],method=r['method'],domain=r['domain'],J=r['J'],MAE=r['MAE'],
            J_change_percent=100*(r['J']/ref['J']-1),MAE_change_percent=100*(r['MAE']/ref['MAE']-1)))
    table(TAB/'source_retention.csv',rel)
    return paired,mt,rel
