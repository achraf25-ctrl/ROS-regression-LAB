from mission import ROOT, MAPS, experiment
import streamlit as st
import json
import pandas as pd
import numpy as np

st.set_page_config(page_title='ROS Regression Lab · Studio',layout='wide')
st.markdown('<style>.block-container{padding-top:2.9rem;padding-bottom:1rem}iframe{border:0}</style>',unsafe_allow_html=True)
with st.sidebar:
    st.caption('ROS REGRESSION LAB   /   02')
    st.title('Mission setup')
    with st.form('controls'):
        name=st.selectbox('Environment',MAPS)
        seed=st.number_input('First seed',0,1000000,42)
        a=st.slider('Baseline limit · m/s',.2,1.25,.45,.05)
        b=st.slider('Candidate limit · m/s',.2,1.25,.85,.05)
        noise=st.slider('LiDAR noise · σ (m)',0.,.10,.01,.005,format='%.3f')
        n=st.selectbox('Matched pairs',[1,5,10])
        run=st.form_submit_button('Run comparison',type='primary',width='stretch')
    st.caption('One pair runs two controllers on the same layout and seed. Runs are sequential. The sensor noise affects telemetry only.')
base=ROOT/'results'/'studio'
sessions=sorted(base.glob('*/session.json'),reverse=True)
if run or not sessions:
    with st.spinner('Simulating paired missions…'):
        dest=experiment(name,seed,a,b,noise,n)
        sessions.insert(0,dest/'session.json')
        st.session_state['chosen']=sessions[0]
file=st.sidebar.selectbox('Saved session',sessions,format_func=lambda p:p.parent.name,key='chosen')
data=json.loads(file.read_text())
out=file.parent
df=pd.DataFrame(data['rows'])
html=(ROOT/'dashboard'/'replay.html').read_text(encoding='utf8').replace('/*DATA*/',json.dumps(data).replace('<',r'\u003c'))
replay,compare,ai,reports=st.tabs(['Mission replay','A/B comparison','ML analysis','Exports'])
with replay:
    st.iframe(html,height=960)
with compare:
    st.header(data['name']+' · matched trials')
    st.caption('Each success requires reaching the goal before timeout without any sampled contact.')
    summary=df.groupby('profile',sort=False).agg(runs=('seed','size'),speed_limit=('speed','first'),passed=('success','sum'),contacts=('collision_count','sum'),mean_path_m=('path_length','mean'),mean_goal_s=('time_to_goal','mean'))
    st.dataframe(summary,width='stretch')
    delta=int(summary.passed.iloc[1]-summary.passed.iloc[0])
    st.info(f'Candidate minus baseline: {delta:+} successful missions in {len(df)//2} pairs. Descriptive only. Goal time excludes timeouts.')
    metric=st.selectbox('Plot',['collision_count','path_length','simulation_time','min_obstacle_distance','time_to_goal'])
    if df[metric].notna().any():
        st.bar_chart(df.pivot(index='seed',columns='profile',values=metric),stack=False,color=['#43e3c1','#ffb56b'])
    else:
        st.caption('No observations for this metric.')
    st.dataframe(df.drop(columns='provenance'),hide_index=True)
with ai:
    st.header('Telemetry shifts')
    st.write('Isolation Forest learns from the baseline for each seed. The candidate is scored separately. High scores mark unusual motion or sensor readings. They do not establish cause or model accuracy.')
    st.dataframe([dict(seed=y['seed'],flagged_samples=len(y['flags']),samples=len(y['scores']),threshold=y['cutoff']) for x,y in data['pairs']],hide_index=True)
    st.subheader('Failure clusters')
    failed=df.loc[~df.success].copy()
    cols=['collision_count','path_length','simulation_time']
    if len(failed)>=4 and len(failed[cols].drop_duplicates())>=2:
        from ml.clustering import kmeans_baseline
        from sklearn.preprocessing import StandardScaler
        failed['cluster']=kmeans_baseline(StandardScaler().fit_transform(failed[cols]),2).labels
        st.dataframe(failed[['cluster','profile','seed']+cols].sort_values('cluster'),hide_index=True)
        st.caption('K-means groups similar outcomes into two clusters. Cluster numbers are arbitrary.')
    else:
        st.info('Need at least four unsuccessful runs with two distinct feature vectors. Try five Warehouse pairs.')
with reports:
    st.header('Export this session')
    st.download_button('Interactive replay · HTML',html,'replay.html','text/html')
    for item,mime in [('summary.csv','text/csv'),('session.json','application/json')]:
        st.download_button(item,(out/item).read_bytes(),item,mime)
    st.caption('Open the HTML separately to print to PDF. Raw trajectories, LiDAR and settings are in the folder below.')
    st.code(str(out))
