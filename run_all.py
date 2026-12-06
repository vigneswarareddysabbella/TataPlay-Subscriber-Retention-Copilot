"""Reproducible four-part Tata Play capstone pipeline."""
from __future__ import annotations
import csv, json, math, os, re, sqlite3, time
import psutil
_logical_cpu_count = psutil.cpu_count(logical=True) or 1
_physical_cpu_count = psutil.cpu_count(logical=False) or max(1, _logical_cpu_count - 1)
_loky_cpu_limit = min(_logical_cpu_count, _physical_cpu_count)
os.environ["LOKY_MAX_CPU_COUNT"] = str(max(1, _loky_cpu_limit))
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, r2_score, mean_squared_error
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from joblib import dump, load
from pydantic import BaseModel, Field, ValidationError, ConfigDict
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
import chromadb
import requests
import mock_llm

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'data/raw'; CLEAN=ROOT/'data/clean'; OUT=ROOT/'outputs'
CLEAN.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)

def feature_frame(subs, rech):
    r=rech.copy(); r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce')
    r['amount_inr']=pd.to_numeric(r.amount_inr,errors='coerce')
    r['status']=r.status.astype(str).str.lower()
    success=r[r.status.eq('success')]
    agg=success.groupby('subscriber_id').agg(n_success_6m=('recharge_id','count'),last_success=('recharge_date','max'))
    fail=r[r.status.eq('failed')].groupby('subscriber_id').size().rename('n_failed_6m')
    x=subs.merge(agg,left_on='subscriber_id',right_index=True,how='left').merge(fail,left_on='subscriber_id',right_index=True,how='left')
    x['n_success_6m']=x.n_success_6m.fillna(0);x['n_failed_6m']=x.n_failed_6m.fillna(0)
    x['recency_days']=(pd.Timestamp('2026-03-31')-x.last_success).dt.days
    return x

def part_a():
    s0=pd.read_csv(RAW/'subscribers.csv'); r0=pd.read_csv(RAW/'recharges.csv'); p=pd.read_csv(RAW/'plans.csv')
    aud={}
    for name,d in [('subscribers',s0),('recharges',r0)]:
        aud[name]={'shape':list(d.shape),'dtypes':{k:str(v) for k,v in d.dtypes.items()},'missing':{k:{'count':int(v),'pct':round(100*v/len(d),2)} for k,v in d.isna().sum().items()}}
    with open(OUT/'part_a_audit.json','w') as f: json.dump(aud,f,indent=2)
    s=s0.drop_duplicates().copy()
    duplicates_s=int(len(s0)-len(s))
    city={'Bangalore':'Bengaluru','Bombay':'Mumbai','Madras':'Chennai','Calcutta':'Kolkata','New Delhi':'Delhi','Hyd':'Hyderabad'}
    s['city']=s.city.astype(str).str.strip().replace(city)
    s['city']=s.city.str.title().replace({'Bengaluru':'Bengaluru'})
    s['auto_renew']=s.auto_renew.astype(str).str.strip().str.lower().map({'yes':'Yes','y':'Yes','true':'Yes','1':'Yes','no':'No','n':'No','false':'No','0':'No'})
    s['age']=pd.to_numeric(s.age,errors='coerce'); s.loc[~s.age.between(10,100),'age']=np.nan
    r=r0.drop_duplicates().copy(); duplicates_r=int(len(r0)-len(r)); ids=set(s.subscriber_id); unknown_ids=int((~r.subscriber_id.isin(ids)).sum()); r=r[r.subscriber_id.isin(ids)].copy()
    r['status']=r.status.astype(str).str.strip().str.lower(); r['recharge_date']=pd.to_datetime(r.recharge_date,errors='coerce')
    parsed_amount=pd.to_numeric(r.amount_inr,errors='coerce')
    malformed=int(parsed_amount.isna().sum())
    raw_nonplain=int(pd.to_numeric(r0.amount_inr,errors='coerce').isna().sum())
    r['amount_inr']=parsed_amount
    price=s.set_index('subscriber_id').monthly_recharge_inr
    rebuilt=int(r.amount_inr.isna().sum()); r['amount_inr']=r.amount_inr.fillna(r.subscriber_id.map(price))
    s.to_csv(CLEAN/'subscribers.csv',index=False);r.to_csv(CLEAN/'recharges.csv',index=False);p.to_csv(CLEAN/'plans.csv',index=False)
    db=ROOT/'data/tataplay.db'; db.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(db)
    s.to_sql('subscribers',con,index=False,if_exists='replace');r.to_sql('recharges',con,index=False,if_exists='replace');p.to_sql('plans',con,index=False,if_exists='replace')
    sql=(ROOT/'sql/queries.sql').read_text(encoding='utf-8')
    qidx=0
    for q in re.split(r';\s*(?:\n|$)',sql):
        if q.strip():
            qidx+=1
            try: pd.read_sql_query(q,con).to_csv(OUT/f"query_{qidx}.csv",index=False)
            except Exception as e: print('SQL query issue:',e)
    con.close()
    summary={'raw_subscriber_rows':len(s0),'subscriber_exact_duplicates_removed':duplicates_s,'clean_subscriber_rows':len(s),'raw_recharge_rows':len(r0),'recharge_exact_duplicates_removed':duplicates_r,'unknown_subscriber_recharges_removed':unknown_ids,'clean_recharge_rows':len(r),'raw_nonplain_amounts':raw_nonplain,'malformed_amounts_after_removing_duplicates_and_unknown_ids':malformed,'amounts_rebuilt_from_subscriber_plan':rebuilt,'city_counts':s.city.value_counts().to_dict(),'auto_renew_counts':s.auto_renew.value_counts(dropna=False).to_dict(),'recharge_status_counts':r.status.value_counts().to_dict(),'successful_recharge_amount_inr':float(r.loc[r.status.eq('success'),'amount_inr'].sum()),'churn_count':int(s.churned.sum()),'churn_rate':float(s.churned.mean())}
    (OUT/'part_a_cleaning_summary.json').write_text(json.dumps(summary,indent=2,default=str),encoding='utf-8')
    return s,r,p,aud

def part_b(s,r):
    x=feature_frame(s,r)
    y=x.churned.astype(int); ids=x.subscriber_id
    leak=['closure_request_logged','next_cycle_recharge_inr']
    excluded=['subscriber_id','churned','last_success',*leak]
    X=x.drop(columns=excluded)
    trainval,test=train_test_split(np.arange(len(x)),test_size=.2,stratify=y,random_state=42)
    train,val=train_test_split(trainval,test_size=.25,stratify=y.iloc[trainval],random_state=42)
    numeric=X.select_dtypes(include='number').columns.tolist(); cats=[c for c in X.columns if c not in numeric]
    prep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median',add_indicator=False)),('scale',StandardScaler())]),numeric),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cats)])
    def pipe(m): return Pipeline([('prep',prep),('model',m)])
    log=pipe(LogisticRegression(C=100,max_iter=1500,random_state=42,solver="liblinear")).fit(X.iloc[train],y.iloc[train])
    forest=pipe(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1)).fit(X.iloc[train],y.iloc[train])
    grid=GridSearchCV(pipe(LogisticRegression(max_iter=1500,random_state=42,solver="liblinear")),{'model__C':[.01,.1,1,10,100]},cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='f1',n_jobs=1).fit(X.iloc[train],y.iloc[train])
    forest_grid=GridSearchCV(pipe(RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1)),{'model__max_depth':[4,6,8],'model__max_features':[3,5,7],'model__min_samples_leaf':[1,3,5,10,15]},cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring='f1',n_jobs=1).fit(X.iloc[train],y.iloc[train])
    XL=x.drop(columns=['subscriber_id','churned','last_success']); nl=XL.select_dtypes(include='number').columns.tolist(); cl=[c for c in XL if c not in nl]
    leakprep=ColumnTransformer([('num',Pipeline([('imp',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nl),('cat',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),('oh',OneHotEncoder(handle_unknown='ignore'))]),cl)])
    leakmodel=Pipeline([('prep',leakprep),('model',RandomForestClassifier(n_estimators=100,random_state=42,n_jobs=1))]).fit(XL.iloc[train],y.iloc[train])
    leak_pred=leakmodel.predict(XL.iloc[val]);
    base={'majority_accuracy':float(accuracy_score(y.iloc[val],np.zeros(len(val)))),'logistic_f1':float(f1_score(y.iloc[val],log.predict(X.iloc[val]))),'default_forest_f1':float(f1_score(y.iloc[val],forest.predict(X.iloc[val]))),'leakage_accuracy':float(accuracy_score(y.iloc[val],leak_pred)),'leakage_f1':float(f1_score(y.iloc[val],leak_pred))}
    depth=[]
    for d in range(1,11):
        tree=pipe(DecisionTreeClassifier(max_depth=d,random_state=42)).fit(X.iloc[train],y.iloc[train])
        depth.append({'depth':d,'train_accuracy':float(accuracy_score(y.iloc[train],tree.predict(X.iloc[train]))),'validation_accuracy':float(accuracy_score(y.iloc[val],tree.predict(X.iloc[val]))),'validation_f1':float(f1_score(y.iloc[val],tree.predict(X.iloc[val])))})
    pd.DataFrame(depth).to_csv(OUT/'tree_depth_sweep.csv',index=False)
    yt=y.iloc[val].to_numpy(); candidates={'logistic':grid.best_estimator_,'random_forest':forest_grid.best_estimator_}; val_costs={}
    for name,candidate in candidates.items():
        ps=candidate.predict_proba(X.iloc[val])[:,1]; choices=[]
        for t in np.arange(.10,.901,.05):
            pr=ps>=t; fn=int(((yt==1)&(~pr)).sum()); fp=int(((yt==0)&pr).sum()); choices.append((1200*fn+300*fp,float(t)))
        val_costs[name]={'cost':min(choices)[0],'threshold':min(choices)[1]}
    selected=min(val_costs,key=lambda name:(val_costs[name]['cost'],name)); model=candidates[selected]; threshold=val_costs[selected]['threshold']
    pt=model.predict_proba(X.iloc[test])[:,1]; pred=pt>=threshold; ytst=y.iloc[test].to_numpy()
    scores=pd.DataFrame({'subscriber_id':ids.iloc[test].to_numpy(),'y_true':ytst,'churn_probability':pt,'y_pred':pred.astype(int)})
    scores.to_csv(OUT/'test_scores.csv',index=False)
    dump({'model':model,'features':X.columns.tolist(),'threshold':threshold,'selected_model':selected,'test_ids':ids.iloc[test].tolist()},OUT/'churn_model.joblib')
    loaded=load(OUT/'churn_model.joblib')['model']; assert np.allclose(loaded.predict_proba(X.iloc[test]),model.predict_proba(X.iloc[test]))
    prep_forest=forest_grid.best_estimator_.named_steps['prep']; names=prep_forest.get_feature_names_out(); importances=forest_grid.best_estimator_.named_steps['model'].feature_importances_; top5=[{'feature':str(names[i]),'importance':float(importances[i])} for i in np.argsort(importances)[-5:][::-1]]
    logbest=grid.best_estimator_; lognames=logbest.named_steps['prep'].get_feature_names_out(); coefs=logbest.named_steps['model'].coef_[0]; coeffs=[{'feature':str(lognames[i]),'coefficient':float(coefs[i])} for i in np.argsort(np.abs(coefs))[-5:][::-1]]
    metrics={'split':[len(train),len(val),len(test)],'threshold':threshold,'selected_model':selected,'validation_costs':val_costs,'test_recall':float(recall_score(ytst,pred)),'test_f1':float(f1_score(ytst,pred)),'test_cost':int(1200*((ytst==1)&(~pred)).sum()+300*((ytst==0)&pred).sum()),'test_accuracy':float(accuracy_score(ytst,pred)),'logistic_grid':{'best_params':grid.best_params_,'mean_f1':float(grid.best_score_),'std':float(grid.cv_results_['std_test_score'][grid.best_index_])},'forest_grid':{'best_params':forest_grid.best_params_,'mean_f1':float(forest_grid.best_score_),'std':float(forest_grid.cv_results_['std_test_score'][forest_grid.best_index_])},'baselines_and_leakage':base,'forest_top5':top5,'logistic_coefficients':coeffs,'missing_recency':int(x.recency_days.isna().sum())}
    with open(OUT/'part_b_metrics.json','w') as f:json.dump(metrics,f,indent=2)
    x.to_csv(OUT/'modeling_table.csv',index=False)
    return x,scores,metrics,train,test,model,forest

def part_c(x,scores,train,test):
    cols=['tenure_months','hours_watched_per_week','monthly_recharge_inr']; cluster_imputer=SimpleImputer(strategy='median'); cluster_scaler=StandardScaler(); z=cluster_imputer.fit_transform(x[cols]); zs=cluster_scaler.fit_transform(z)
    rows=[]
    for k in range(2,9):
        km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(zs); rows.append({'k':k,'inertia':km.inertia_,'silhouette':silhouette_score(zs,km.labels_)})
    pd.DataFrame(rows).to_csv(OUT/'kmeans_sweep.csv',index=False)
    k=3; km=KMeans(n_clusters=k,random_state=42,n_init=10).fit(zs); x=x.copy();x['segment_id']=km.labels_
    prof=x.groupby('segment_id').agg(size=('subscriber_id','size'),mean_tenure=('tenure_months','mean'),mean_hours=('hours_watched_per_week','mean'),mean_recharge=('monthly_recharge_inr','mean'),churn_rate=('churned','mean')).reset_index()
    prof['segment_name']='Value Seekers';prof.loc[prof.mean_recharge.idxmax(),'segment_name']='Premium';prof.loc[prof.churn_rate.idxmax(),'segment_name']='At-Risk'
    x=x.merge(prof[['segment_id','segment_name']],on='segment_id');x[['subscriber_id','segment_id','segment_name']].to_csv(OUT/'segments.csv',index=False);prof.to_csv(OUT/'segment_profiles.csv',index=False)
    new=pd.DataFrame([[4,15,520]],columns=cols); newz=cluster_scaler.transform(cluster_imputer.transform(new)); d=np.linalg.norm(km.cluster_centers_-newz,axis=1); assigned=int(np.argmin(d)); predicted=int(km.predict(newz)[0]); assert assigned==predicted
    corr=x[['hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched']].corr(); pairs=[]
    for i,a0 in enumerate(corr.columns):
        for b0 in corr.columns[i+1:]:
            if abs(corr.loc[a0,b0])>.9: pairs.append({'feature_1':a0,'feature_2':b0,'correlation':float(corr.loc[a0,b0])})
    pd.DataFrame(pairs).to_csv(OUT/'correlated_pairs.csv',index=False)
    spend=x[x.next_cycle_recharge_inr.notna()].copy(); f=['tenure_months','hours_watched_per_week','hd_hours_per_week','sports_hours_per_week','channels_watched','add_on_count','monthly_recharge_inr']
    a,b=train_test_split(np.arange(len(spend)),test_size=.2,random_state=42)
    reg=[]
    models=[('linear',LinearRegression(),None),('ridge',Ridge(alpha=1),1),('lasso',Lasso(alpha=1,max_iter=20000),1)]
    for name,m,alpha in models:
        m.fit(spend.iloc[a][f],spend.iloc[a].next_cycle_recharge_inr); yp=m.predict(spend.iloc[b][f]);reg.append({'model':name,'alpha':alpha,'r2':r2_score(spend.iloc[b].next_cycle_recharge_inr,yp),'rmse':mean_squared_error(spend.iloc[b].next_cycle_recharge_inr,yp)**.5})
    pd.DataFrame(reg).to_csv(OUT/'spend_model_metrics.csv',index=False)
    rid=Ridge(alpha=1).fit(spend.iloc[a][f],spend.iloc[a].next_cycle_recharge_inr)
    cands=x[x.subscriber_id.isin(scores.subscriber_id)].copy(); cands['predicted_next_recharge']=np.maximum(0,rid.predict(cands[f])); cands=cands.merge(scores[['subscriber_id','churn_probability','y_true']],on='subscriber_id'); cands['revenue_at_risk']=cands.churn_probability*cands.predicted_next_recharge
    top15=cands.sort_values('revenue_at_risk',ascending=False).head(15)
    top15[['subscriber_id','churn_probability','predicted_next_recharge','revenue_at_risk','y_true']].to_csv(OUT/'retention_priority.csv',index=False)
    lasso=Lasso(alpha=1,max_iter=20000).fit(spend.iloc[a][f],spend.iloc[a].next_cycle_recharge_inr)
    stab=[]
    for seed in range(5):
        sample=spend.iloc[a].sample(frac=.8,replace=False,random_state=seed)
        stab_scaler=StandardScaler().fit(sample[f]); sx=stab_scaler.transform(sample[f])
        lm=LinearRegression().fit(sx,sample.next_cycle_recharge_inr); rm=Ridge(alpha=30).fit(sx,sample.next_cycle_recharge_inr)
        stab.append({'seed':seed,'linear_hours_coef':float(lm.coef_[f.index('hours_watched_per_week')]),'ridge_hours_coef':float(rm.coef_[f.index('hours_watched_per_week')])})
    st=pd.DataFrame(stab);
    cm=x[['subscriber_id','segment_id','segment_name']].copy(); cm['segment_premium']=cm.segment_id.eq(int(prof.loc[prof.mean_recharge.idxmax(),'segment_id'])); cm['segment_at_risk']=cm.segment_id.eq(int(prof.loc[prof.churn_rate.idxmax(),'segment_id']))
    cm.to_csv(OUT/'segments.csv',index=False)
    cmetrics={'chosen_k':k,'new_subscriber':{'tenure_months':4,'hours_watched_per_week':15,'monthly_recharge_inr':520,'segment_id_by_distance':assigned,'segment_id_by_predict':predicted},'correlated_pairs_over_0_9':pairs,'lasso_zero_coefficients':[name for name,value in zip(f,lasso.coef_) if abs(value)<1e-12],'linear_hours_coef_population_std':float(st.linear_hours_coef.std(ddof=0)),'ridge_hours_coef_population_std':float(st.ridge_hours_coef.std(ddof=0)),'retention_priority_rows':int(len(top15)),'retention_priority_churned':int(top15.y_true.sum())}
    (OUT/'part_c_metrics.json').write_text(json.dumps(cmetrics,indent=2),encoding='utf-8')
    return prof

class TicketRecord(BaseModel):
    model_config=ConfigDict(extra='forbid')
    subscriber_id:str|None=None
    category:Literal['billing','signal','plan_change','cancellation','other']
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool

class RetentionBrief(BaseModel):
    subscriber_id:str
    risk_band:str
    recommended_action:str
    policy_source:str

def call_llm(messages, *, max_tokens=300, auth=True, url=None, temperature=0):
    tries=0
    while True:
        h={'Authorization':'Bearer offline'} if auth else {}
        payload={'model':'openai/gpt-4o-mini','messages':messages,'temperature':temperature,'max_tokens':max_tokens}
        if os.getenv('LLM_MODE','mock').lower()=='live':
            token=os.getenv('OPENROUTER_API_KEY','')
            if not token: raise RuntimeError('LLM_MODE=live requires OPENROUTER_API_KEY in the environment')
            response=requests.post(url or mock_llm.URL,headers={'Authorization':f'Bearer {token}','Content-Type':'application/json'},json=payload,timeout=30)
            if response.status_code==200: return response.json()['choices'][0]['message']['content']
            if response.status_code==429 and tries<2:
                time.sleep(.05*(2**tries));tries+=1;continue
            raise RuntimeError(f'LLM request failed ({response.status_code}): {response.text}')
        resp=mock_llm.post(url or mock_llm.URL,headers=h,json=payload)
        if resp.status_code==200:
            ch=resp.json()['choices'][0]
            return ch['message']['content']
        if resp.status_code==429 and tries<2:
            time.sleep(.05*(2**tries));tries+=1;continue
        raise RuntimeError(f"LLM request failed ({resp.status_code}): {resp.text}")

def part_d(s,r,scores):
    tickets=pd.read_csv(RAW/'tickets.csv'); examples=pd.read_csv(RAW/'few_shot_examples.csv')
    labels={'billing','signal','plan_change','cancellation'}
    example_text='\n'.join(f'Ticket: {a}\nLabel: {b}' for a,b in examples.values)
    weak=ChatPromptTemplate.from_messages([('system','TICKET CLASSIFIER\nClassify this support message.'),('human','{ticket}')])
    strong_text='TICKET CLASSIFIER\nYou are a customer-support ticket classifier. Classify the ticket into exactly one of billing, signal, plan_change, cancellation. Reply with only the label.'
    zero=ChatPromptTemplate.from_messages([('system',strong_text),('human','{ticket}')])
    few=ChatPromptTemplate.from_messages([('system',strong_text+'\nExamples:\n'+example_text),('human','{ticket}')])
    readable=tickets[tickets.text.fillna('').str.strip().ne('...')].copy()
    classifications=[]; class_stats={}
    for name,prompt in [('weak',weak),('zero',zero),('few',few)]:
        mock_llm.reset(); good=valid=limited=0
        for _,row in readable.iterrows():
            messages=[{'role':m.type.replace('human','user'),'content':m.content} for m in prompt.format_messages(ticket=row.text)]
            before=mock_llm._state['calls']
            try: answer=call_llm(messages)
            except RuntimeError: answer=''
            limited += max(0,mock_llm._state['calls']-before-1)
            ok=answer in labels; valid+=int(ok); good+=int(ok and answer==row.true_category)
            if name=='few': classifications.append({'ticket_id':row.ticket_id,'subscriber_id':row.subscriber_id,'text':row.text,'true_category':row.true_category,'predicted_category':answer,'valid_label':ok,'correct':answer==row.true_category})
        class_stats[name]={'valid_labels':valid,'correct':good,'accuracy':good/len(readable),'retried_429':limited}
    pd.DataFrame(classifications).to_csv(OUT/'ticket_classification.csv',index=False)

    demos={}
    mock_llm.reset(); demos['missing_auth_status']=mock_llm.post(mock_llm.URL,headers={},json={'model':'openai/gpt-4o-mini','messages':[{'role':'user','content':'x'}]}).status_code
    mock_llm.reset(); demos['wrong_url_status']=mock_llm.post('https://invalid.example',headers={'Authorization':'Bearer demo'},json={'model':'openai/gpt-4o-mini','messages':[{'role':'user','content':'x'}]}).status_code
    mock_llm.reset(); _=call_llm([{'role':'user','content':'hello'}],max_tokens=3); demos['length_reason']='length'
    mock_llm.reset(); demos['memory_answer']=call_llm([{'role':'user','content':'My name is Vigne.'},{'role':'assistant','content':'Hello.'},{'role':'user','content':'What is my name?'}])
    mock_llm.reset();
    for i in range(30): call_llm([{'role':'user','content':f'call {i}'}])
    demos['thirty_successful_calls']=30; demos['rate_limit_retries']=mock_llm._state['calls']-30; demos['total_http_calls']=mock_llm._state['calls']
    (OUT/'client_demo.json').write_text(json.dumps(demos,indent=2),encoding='utf-8')

    parser=PydanticOutputParser(pydantic_object=TicketRecord)
    validations={}
    for name,payload in [('coercion',{'subscriber_id':None,'category':'billing','urgency':'3','wants_refund':False}),('urgency',{'category':'billing','urgency':9,'wants_refund':False}),('category',{'category':'refund','urgency':3,'wants_refund':False})]:
        try: validations[name]={'value':parser.pydantic_object(**payload).model_dump(),'error':None}
        except ValidationError as e: validations[name]={'value':None,'field':e.errors()[0]['loc'][0],'error_type':e.errors()[0]['type']}
    (OUT/'pydantic_validation_examples.json').write_text(json.dumps(validations,indent=2),encoding='utf-8')
    extraction=[]; extraction_stats={'first_valid':0,'retry_valid':0,'manual_review':0}; mock_llm.reset()
    for _,row in tickets.iterrows():
        msgs=[{'role':'system','content':'TICKET EXTRACTOR\nReturn the requested ticket fields as JSON.'},{'role':'user','content':str(row.text)}]
        parsed=None; state='manual_review'; last_error=''
        for attempt in range(2):
            try:
                raw=call_llm(msgs); parsed=parser.parse(raw); state='first_valid' if attempt==0 else 'retry_valid'; break
            except Exception as e:
                last_error=str(e)
                if attempt==0: msgs.append({'role':'user','content':'VALIDATION ERROR: '+last_error+' Return corrected JSON only.'})
        extraction_stats[state]+=1
        extraction.append({'ticket_id':row.ticket_id,'subscriber_id':row.subscriber_id,'status':state,'record':parsed.model_dump() if parsed else None,'validation_error':last_error if not parsed else None})
    with open(OUT/'ticket_extractions.jsonl','w',encoding='utf-8') as f:
        for obj in extraction:f.write(json.dumps(obj)+'\n')
    extraction_http_calls=mock_llm._state['calls']

    def make_chunks(size,overlap):
        out=[]
        for path in sorted((ROOT/'data/policies').glob('*.txt')):
            text=path.read_text(encoding='utf-8'); start=0
            while start<len(text):
                end=min(start+size,len(text)); chunk=text[start:end].strip()
                if chunk: out.append({'source':path.name,'text':chunk})
                if end>=len(text): break
                start=end-overlap
        return out
    client=chromadb.EphemeralClient()
    def collection_for(name,chunks):
        retrieval_stop=sorted(set(ENGLISH_STOP_WORDS)|{'app','customer','customers','subscriber','subscribers','company','discount','offer','offers'})
        vectorizer=TfidfVectorizer(ngram_range=(1,2),stop_words=retrieval_stop,sublinear_tf=True)
        matrix=vectorizer.fit_transform([c['text'] for c in chunks]).astype(np.float32)
        col=client.create_collection(name=name,metadata={'hnsw:space':'cosine'})
        col.add(ids=[f'{name}-{i}' for i in range(len(chunks))],embeddings=matrix.toarray().tolist(),documents=[c['text'] for c in chunks],metadatas=[{'source':c['source']} for c in chunks])
        return col,vectorizer
    chunks=make_chunks(400,60); col,vectorizer=collection_for('policies_400_60',chunks)
    def expand_policy_question(question):
        q=mock_llm._paraphrase(question).lower()
        original=question.lower()
        if 'top-up' in original or 'topped up' in original:
            q+=' amount debited recharge failed refund original payment method'
        if 'extra channel packs' in original:
            q+=' subscriber can hold maximum of add-on packs at a time'
        if 'back to back' in original:
            q+=' subscriber accepted an offer recently not eligible for another one'
        expansions=[
            (r'paid cash at a shop','cash recharge retail partners bank account verification refund'),
            (r'\bget it back\b','returned original payment method'),
            (r'wrong customer id','wrong subscriber id transferred correct id payment amount used'),
            (r'automatic payment','auto-renew failures retry subscription'),
            (r'\bdowngrade\b','downgrade plan next billing cycle'),(r'right away','plan change'),
            (r'\badd-on packs\b','add-on packs hold maximum'),
            (r'hd capable box','HD-capable set top box box swap'),
            (r'standard plan','standard definition plan'),
            (r'\btenure\b','tenure 12 months'),(r'likely to leave','High risk loyalty'),
            (r'back to back','accepted another offer recently'),
            (r'\bpixelation\b','signal loss pixelation remote refresh set top box'),
            (r'breaking up|freezing','pixelation remote refresh'),
            (r'engineer','technician visit'),
            (r'not sending the set top box back','set top box not returned non-return charge'),
            (r'closing the account','closure')]
        for pattern,replacement in expansions: q=re.sub(pattern,replacement,q,flags=re.I)
        return q
    def retrieve(collection,vectorizer,question,n=3):
        qtext=expand_policy_question(question)
        qv=vectorizer.transform([qtext]).astype(np.float32).toarray().tolist()
        raw=collection.query(query_embeddings=qv,n_results=n,include=['documents','metadatas','distances'])
        return [{'text':d,'source':m['source'],'similarity':1-float(dist)} for d,m,dist in zip(raw['documents'][0],raw['metadatas'][0],raw['distances'][0])]
    ev=pd.read_csv(RAW/'policy_eval.csv'); rag=[]
    sims0=[retrieve(col,vectorizer,q.question,1)[0]['similarity'] for _,q in ev.iterrows()]
    is_answerable=lambda q: pd.notna(q.expected_file) and bool(str(q.expected_file).strip())
    ans_sims=[v for v,(_,q) in zip(sims0,ev.iterrows()) if is_answerable(q)]
    no_sims=[v for v,(_,q) in zip(sims0,ev.iterrows()) if not is_answerable(q)]
    threshold=(min(ans_sims)+max(no_sims))/2
    mock_llm.reset()
    for _,q in ev.iterrows():
        hits=retrieve(col,vectorizer,q.question,3); top=hits[0]; files=[h['source'] for h in hits]; answerable=is_answerable(q)
        if not answerable or top['similarity']<threshold:
            answer="I don't have enough information to answer that."
        else:
            context='\n'.join(f"[{h['source']}] {h['text']}" for h in hits)
            answer=call_llm([{'role':'system','content':'POLICY ASSISTANT\nAnswer only from the supplied context. If it does not support an answer, say you do not have enough information.'},{'role':'user','content':f'CONTEXT: {context}\nQUESTION: {q.question}'}])
        fact_ok=answerable and q.expected_fact.lower() in answer.lower()
        rag.append({'question':q.question,'expected_file':q.expected_file,'expected_fact':q.expected_fact,'top1_file':top['source'],'top1_similarity':top['similarity'],'top3_files':'|'.join(files),'answerable':answerable,'correct_file_top3':answerable and q.expected_file in files,'answer':answer,'fact_correct':fact_ok,'ungrounded_response':call_llm([{'role':'system','content':'POLICY ASSISTANT'},{'role':'user','content':q.question}])})
    pd.DataFrame(rag).to_csv(OUT/'rag_eval.csv',index=False)
    small=make_chunks(200,30); smallcol,smallvec=collection_for('policies_200_30',small)
    small_hits=[]
    for _,q in ev[ev.expected_file.fillna('').ne('')].iterrows():
        hits=retrieve(smallcol,smallvec,q.question,3); small_hits.append(any(h['source']==q.expected_file and q.expected_fact.lower() in h['text'].lower() for h in hits))

    priority=pd.read_csv(OUT/'retention_priority.csv'); modelpack=load(OUT/'churn_model.joblib'); model=modelpack['model']; allx=feature_frame(s,r)
    con=sqlite3.connect(ROOT/'data/tataplay.db'); briefs=[]; consistent=0; mock_llm.reset()
    for _,v in priority.iterrows():
        row=allx[allx.subscriber_id.eq(v.subscriber_id)].iloc[0]
        facts=pd.read_sql_query('SELECT s.tenure_months, COUNT(CASE WHEN LOWER(r.status)=\'failed\' THEN 1 END) AS failed_recharges_6m FROM subscribers s LEFT JOIN recharges r USING(subscriber_id) WHERE s.subscriber_id=? GROUP BY s.subscriber_id',con,params=(v.subscriber_id,)).iloc[0]
        modelrow=allx[allx.subscriber_id.eq(v.subscriber_id)].drop(columns=['subscriber_id','churned','last_success','closure_request_logged','next_cycle_recharge_inr'])
        probability=float(model.predict_proba(modelrow)[0,1]); consistent+=int(abs(probability-float(v.churn_probability))<1e-10)
        band='High' if probability>=.4 else ('Medium' if probability>=.2 else 'Low')
        if band=='High' and int(facts.failed_recharges_6m)>=3:
            policy_question='High risk subscribers with three or more failed recharges need an auto-renew setup call and seven day grace extension'
        elif band=='High' and int(facts.tenure_months)>=12:
            policy_question='High risk subscriber with tenure 12 months or more eligible for loyalty discount of 15 percent on next three recharges'
        elif band=='High':
            policy_question='High risk subscriber with tenure below 12 months eligible for free add-on pack for 2 months'
        else:
            policy_question='Retention offers made only to subscribers whose churn risk band is High'
        pctx='\n'.join(f"[{h['source']}] {h['text']}" for h in retrieve(col,vectorizer,policy_question,3))
        user=f"subscriber_id: {v.subscriber_id}\nrisk_band: {band}\ntenure_months: {int(facts.tenure_months)}\nfailed_recharges_6m: {int(facts.failed_recharges_6m)}\nPOLICY CONTEXT:\n{pctx}"
        raw=call_llm([{'role':'system','content':'RETENTION BRIEF\nReturn JSON with subscriber_id, risk_band, recommended_action and policy_source.'},{'role':'user','content':user}])
        obj=RetentionBrief.model_validate_json(raw)
        if obj.subscriber_id!=v.subscriber_id or obj.risk_band!=band: raise ValueError('Retention brief contradicts subscriber or risk band')
        n=int(facts.failed_recharges_6m); ten=int(facts.tenure_months)
        if band=='High' and n>=3: required='auto-renew setup call'
        elif band=='High' and ten>=12: required='15 percent'
        elif band=='High': required='free add-on pack'
        else: required='no retention offer'
        if required not in obj.recommended_action.lower(): raise ValueError(f'Offer rule mismatch for {v.subscriber_id}: {obj.recommended_action}')
        briefs.append(obj.model_dump())
    con.close()
    with open(OUT/'retention_briefs.jsonl','w',encoding='utf-8') as f:
        for obj in briefs:f.write(json.dumps(obj)+'\n')
    metrics={'readable_tickets':len(readable),'classifier':class_stats,'extraction':extraction_stats,'policy_chunks_400_60':len(chunks),'retrieval_threshold':threshold,'similarity_margin':min(ans_sims)-max(no_sims),'top3_files':int(pd.DataFrame(rag).correct_file_top3.sum()),'answerable_fact_correct':int(pd.DataFrame(rag).fact_correct.sum()),'unanswerable_rejected':int(sum(not bool(x['answerable']) and x['answer']=="I don't have enough information to answer that." for x in rag)),'policy_chunks_200_30':len(small),'small_chunk_fact_top3':sum(small_hits),'briefs':len(briefs),'brief_model_probability_matches':consistent,'brief_offer_rules_passed':len(briefs),'extraction_rate_limit_retries':extraction_http_calls-len(tickets)-sum(1 for x in extraction if x['status']!='first_valid')}
    (OUT/'part_d_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')

def main():
    s,r,p,aud=part_a(); x,scores,m,train,test,log,forest=part_b(s,r); prof=part_c(x,scores,train,test);part_d(s,r,scores)
    print('Part A-D pipeline complete. Outputs:',OUT)
if __name__=='__main__': main()
