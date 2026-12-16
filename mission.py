"""Local, sequential paired experiments. No ROS runtime needed."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import csv, json, math, time, uuid
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
import numpy as np
from adapters.base import ScenarioConfig
from adapters.lightweight import NavigationConfig, SimulationConfig, LightweightSimulator, LightweightAdapter, clearance

MAPS=['Warehouse','Slalom','Corridor','Open floor','Crossing','Chicane','Pillars','Offset gate']
ROOT=Path(__file__).resolve().parent
def box(x,y,w,h):
    return dict(type='box',pose=dict(x=x,y=y),size=dict(x=w,y=h))
def disk(x,y,r):
    return dict(type='cylinder',pose=dict(x=x,y=y),size=dict(radius=r))

def scene(name,seed):
    rng=np.random.default_rng(seed)
    shift=round(float(rng.uniform(-.25,.25)),2)
    layouts=[
        [box(x,y+shift,1.1,1.65) for x,y in [(2,0),(4.1,1.1),(6,-.35),(2,2.55),(4.1,-2.2),(6,2.35)]],
        [disk(x,y+shift,.54) for x,y in [(1.8,.2),(3.9,-.35),(6,.33)]],
        [box(4,y+shift,7,.26) for y in (-.78,.78)],[],
        [box(3,shift,.75,2),disk(5.6,1,.7),disk(6,-1.4,.62)],
        [box(2.4,.95+shift,.6,3),box(5.4,-.95+shift,.6,3)],
        [disk(x,y+shift,.32) for x,y in [(2,.4),(4,-.4),(6,.4)]],
        [box(4,2+shift,.35,2),box(4,-1.25+shift,.35,2)]]
    return ScenarioConfig(name.replace(' ','_'),'local_2d','differential_drive',
        dict(x=0.,y=0.,yaw=0.),dict(x=8.,y=0.,yaw=0.),layouts[MAPS.index(name)],40,seed)

def simulate(name,seed,speed,noise,label,folder):
    scenario=scene(name,seed)
    nav=NavigationConfig(max_linear_speed=speed,safety_clearance=.15,kp_linear=2.,lidar_num_beams=48,
                         angle_increment=math.tau/48,sensor_noise_std=noise)
    cfg=SimulationConfig(dt=.1,max_duration_sec=40)
    sim=LightweightSimulator(nav,cfg)
    sim.set_seed(seed)
    start=time.perf_counter()
    path,scans,m=sim.simulate(scenario)
    elapsed=time.perf_counter()-start
    states=[]
    for i,q in enumerate(path):
        gap=clearance(q.x,q.y,cfg.robot_radius,scenario.obstacles)
        states.append([round(v,4) for v in (q.timestamp,q.x,q.y,q.theta,q.v_linear,q.v_angular)]+
            [round(gap,4) if math.isfinite(gap) else None,
             [round(float(r),3) for r in scans[i].ranges] if i<len(scans) else []])
    folder.mkdir(parents=True)
    LightweightAdapter._save_trajectory(path,folder/'trajectory.csv')
    LightweightAdapter._save_lidar(scans,folder/'lidar.csv')
    record=dict(run_id=folder.parent.name+'_'+folder.name,scenario_name=scenario.name,seed=seed,
        timestamp=datetime.now().isoformat(),success=m['success'],duration_sec=elapsed,
        metrics=m,bag_path=None,provenance=m['provenance'],profile=label)
    for file,data in [('run_record',record),('metrics',m),('configuration',dict(scenario=asdict(scenario),navigation=asdict(nav),simulation=asdict(cfg)))]:
        (folder/(file+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False))
    return dict(label=label,speed=speed,states=states,metrics=m,plan=sim.plan,obstacles=scenario.obstacles,seed=seed)

def features(rows):
    return np.array([[r[4],abs(r[5]),min(r[7])] for r in rows if r[7]])

def experiment(name='Warehouse',seed=42,a=.45,b=.85,noise=.01,n=1,root=None):
    if n < 1:
        raise ValueError("At least one matched seed is required")
    dest=(root or ROOT/'results'/'studio')/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:5])
    pairs=[]
    for k in range(n):
        pair=[simulate(name,seed+k,speed,noise,label,dest/f'{label}_{seed+k}') for speed,label in [(a,'Baseline'),(b,'Candidate')]]
        pairs.append(pair)
    from sklearn.ensemble import IsolationForest
    for left,right in pairs:
        X,Y=features(left['states']),features(right['states'])
        model=IsolationForest(n_estimators=48,random_state=seed,n_jobs=1,contamination='auto').fit(X)
        scores=-model.score_samples(Y)
        cutoff=float(np.quantile(-model.score_samples(X),.95))
        right.update(scores=scores.round(5).tolist(),cutoff=cutoff,
                     flags=np.flatnonzero(scores>cutoff).tolist())
    rows=[dict(profile=r['label'],speed=r['speed'],**r['metrics']) for pair in pairs for r in pair]
    with (dest/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    data=dict(name=name,noise=noise,pairs=pairs,rows=rows)
    raw=json.dumps(data,allow_nan=False,separators=(',',':'))
    (dest/'session.json').write_text(raw)
    html=(ROOT/'dashboard'/'replay.html').read_text(encoding='utf8').replace('/*DATA*/',raw.replace('<',r'\u003c'))
    (dest/'report.html').write_text(html,encoding='utf8')
    return dest

if __name__=='__main__':
    import sys
    out=experiment(n=5 if '--benchmark' in sys.argv else 1)
    print(out)
    print((out/'summary.csv').read_text())
