"""Tests for the cheap existence certificate (certificate.newton_krawczyk_certify).

Run from the repo root: pytest -q
Needs data/test_1/part0 (fetch.py 0 test_1).
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from certificate import box_contains, newton_krawczyk_certify  # noqa: E402
from certify import Settings  # noqa: E402
from pfdata import Partition  # noqa: E402

# Two Newton steps and a small floor are what the sweep on Kaggle found: one step from GENCO's
# prediction leaves a Newton step large enough that the second-order term fills the box.
CERT = dict(kappa=4.0, floor=1e-8, newton_steps=2)


@pytest.fixture(scope="module")
def part():
    return Partition("test_1", 0)


def test_certifies_stored_true_solution(part):
    """The stored true solution, given as the prediction, is certified, and the box holds it."""
    for s in part.scen[:3]:
        net, b = part.build(s)
        Vm = b.Vm.values
        Va = np.radians(b.Va.values)
        out, box = newton_krawczyk_certify(net, Vm, Va, st=Settings(), **CERT)
        assert out["verdict"] == "CERTIFIED", (s, out.get("reason"))
        assert box is not None
        contained, dist = box_contains(box, Vm, Va)
        assert contained, (s, dist)


def test_rejects_prediction_perturbed_by_0p2_pu(part):
    """A prediction whose PQ voltage magnitudes are 0.2 pu off must not be certified."""
    s = part.scen[0]
    net, b = part.build(s)
    p = part.prediction(s)
    Vm = p.vm_pu.values.copy()
    Va = p.va.values.copy()
    Vm[net.pq] += 0.2
    out, box = newton_krawczyk_certify(net, Vm, Va, st=Settings(), **CERT)
    assert out["verdict"] == "REJECTED"
    assert out["reason"] in ("no_inclusion", "prediction_far_from_solution")


def test_certified_boxes_contain_the_stored_solution(part):
    """Every CERTIFIED box in a 20-scenario smoke set contains the published true solution."""
    certified = 0
    for s in part.scen[:20]:
        net, b = part.build(s)
        p = part.prediction(s)
        Vm_t = b.Vm.values
        Va_t = np.radians(b.Va.values)
        out, box = newton_krawczyk_certify(net, p.vm_pu.values, p.va.values, st=Settings(), **CERT)
        if out["verdict"] != "CERTIFIED":
            continue
        certified += 1
        contained, dist = box_contains(box, Vm_t, Va_t)
        assert contained, (s, dist)
    assert certified > 0
