from pathlib import Path
import ast
import numpy as np
from motor_vibration_lab.core import bearing_freq, synth, envelope_spectrum

def test_bearing_invariants_and_speed_scaling():
    a=bearing_freq(1000); b=bearing_freq(2000)
    assert a['BPFI'] > a['BPFO'] > a['1X'] > 0
    for key in a: assert np.isclose(b[key], 2*a[key])

def test_signal_is_deterministic_finite_and_has_expected_shape():
    t1,x1,f1=synth(1772,'정상'); t2,x2,f2=synth(1772,'정상')
    assert np.array_equal(t1,t2) and np.array_equal(x1,x2) and f1==f2
    assert len(t1)==len(x1)>0 and np.isfinite(x1).all()

def test_envelope_spectrum_contract():
    _,x,_=synth(1772,'외륜'); f,a=envelope_spectrum(x,12000)
    assert f.ndim==a.ndim==1 and f.shape==a.shape
    assert np.all(np.diff(f)>0) and np.isfinite(a).all() and np.all(a>=0)

def test_numeric_modules_do_not_call_rendering_methods():
    banned={'plot','show','plot_rotor'}
    for name in ('core.py','ross_numeric.py'):
        tree=ast.parse((Path('src/motor_vibration_lab')/name).read_text(encoding='utf-8'))
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        attrs={n.func.attr for n in calls if isinstance(n.func,ast.Attribute)}
        assert not (attrs & banned), f'{name}: banned rendering calls {attrs & banned}'
