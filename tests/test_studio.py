import json
from pathlib import Path
import pytest
from adapters.lightweight import clearance
from mission import box,disk,experiment,simulate,scene
from orchestrator.runner import SuiteConfig,SuiteRunner


def test_edge_distance():
    assert clearance(1,0,.18,[box(0,0,1,1)]) == pytest.approx(.32)
    assert clearance(.2,0,.18,[disk(0,0,.1)]) < 0


def test_noise_is_not_contact(tmp_path):
    a,b=[simulate('Slalom',42,.45,s,'test',tmp_path/str(s)) for s in (0,.08)]
    assert a['metrics']==b['metrics']
    assert a['states'][0][7]!=b['states'][0][7]
    assert a['states'][-1][7]==[]
    assert a['states'][1][0]==.1


def test_pair_files(tmp_path):
    p=experiment('Open floor',42,.45,.45,root=tmp_path)
    a,b=json.loads((p/'session.json').read_text())['pairs'][0]
    assert a['states']==b['states']
    assert a['metrics']['min_obstacle_distance'] is None
    assert len(b['scores'])==len(b['states'])-1
    assert '/*DATA*/' not in (p/'report.html').read_text(encoding='utf8')
    assert len(list(p.glob('*/run_record.json')))==2


def test_runner(tmp_path):
    cfg=SuiteConfig('quick',[str(Path(__file__).resolve().parents[1]/'scenarios/simple_navigation.yaml')],
                    seeds=[42],adapter='lightweight',output_dir=str(tmp_path),baseline_dir=str(tmp_path/'base'))
    record,=SuiteRunner(cfg).run_suite()
    assert record.bag_path is None
    assert record.metrics['goal_reached'] and record.success


def test_reject_empty_experiment(tmp_path):
    import pytest
    from mission import experiment

    with pytest.raises(ValueError, match="matched seed"):
        experiment(n=0, root=tmp_path)
    assert not list(tmp_path.iterdir())
