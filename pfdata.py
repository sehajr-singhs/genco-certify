"""Load one downloaded partition of the published GENCO test set and rebuild each scenario's network.

Same tables, same base (100 MVA) and same reconstruction as evaluate.py; factored out so the
fast-certificate runner can reuse it without importing a script.
"""
import os
import numpy as np
import pandas as pd
import scipy.sparse as sp
from certify import Network

BASE = 100.0


class Partition:
    def __init__(self, split, part):
        d = os.path.join("data", split, f"part{part}")
        self.split, self.part, self.dir = split, part, d
        self.bus = pd.read_parquet(os.path.join(d, "bus_data.parquet"))
        self.br = pd.read_parquet(os.path.join(d, "branch_data.parquet"))
        self.gen = pd.read_parquet(os.path.join(d, "gen_data.parquet"))
        self.yb = pd.read_parquet(os.path.join(d, "y_bus_data.parquet"))
        self.pred = pd.read_parquet(os.path.join(d, "genco_predictions.parquet"))
        self.scen = sorted(set(self.bus.scenario.unique()) & set(self.pred.scenario.unique()))
        self._bus = self.bus.groupby("scenario")
        self._br = self.br.groupby("scenario")
        self._gen = self.gen.groupby("scenario")
        self._yb = self.yb.groupby("scenario")
        self._pred = self.pred.groupby("scenario")

    def build(self, s):
        b = self._bus.get_group(s).sort_values("bus")
        n = len(b)
        y = self._yb.get_group(s)
        Y = sp.csr_matrix((y.G.values + 1j * y.B.values, (y.index1.values, y.index2.values)), shape=(n, n))
        pq, pv, ref = (b[c].values > 0.5 for c in ("PQ", "PV", "REF"))
        g = self._gen.get_group(s)
        g = g[g.in_service > 0.5]
        qmin = np.full(n, -np.inf)
        qmax = np.full(n, np.inf)
        agg = g.groupby("bus")[["min_q_mvar", "max_q_mvar"]].sum()
        qmin[agg.index.values.astype(int)] = agg.min_q_mvar.values / BASE
        qmax[agg.index.values.astype(int)] = agg.max_q_mvar.values / BASE
        r = self._br.get_group(s)
        r = r[r.br_status > 0.5]
        c = lambda a, bb: r[a].values + 1j * r[bb].values
        net = Network(
            Y=Y, pq=pq, pv=pv, ref=ref,
            P_spec=(b.Pg.values - b.Pd.values) / BASE, Q_spec=(b.Qg.values - b.Qd.values) / BASE,
            Vm_set=b.Vm.values, Va_ref=float(np.radians(b.Va.values[ref][0])),
            vmin=b.min_vm_pu.values, vmax=b.max_vm_pu.values, Qd=b.Qd.values / BASE,
            qg_min=qmin, qg_max=qmax,
            br_f=r.from_bus.values.astype(int), br_t=r.to_bus.values.astype(int),
            Yff=c("Yff_r", "Yff_i"), Yft=c("Yft_r", "Yft_i"),
            Ytf=c("Ytf_r", "Ytf_i"), Ytt=c("Ytt_r", "Ytt_i"),
            rate=r.rate_a.values / BASE)
        return net, b

    def prediction(self, s):
        return self._pred.get_group(s).sort_values("bus")
