"""
hw_core.py -- the hardware side of the checkpoint campaign (Qiskit parts).

qaoa_swap_network and best_chain are unchanged from the released notebooks.
submit() differs from the original in ONE respect: the metered usage is read with
job.usage() and the raw job.metrics() is stored; if no usage comes back the job is
flagged (usage_ok=False) instead of silently falling back to the model (the bug
in the notebooks of the earlier runs).
"""
import time
import numpy as np
from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister
from qiskit.circuit import ParameterVector
import jbps_core as c

def qaoa_swap_network(inst, reps):
    """QAOA on a linear chain; complete ZZ graph via an odd-even transposition network."""
    h, J, n = inst["h"], inst["J"], inst["n"]
    betas, gammas = ParameterVector("b", reps), ParameterVector("g", reps)
    qc = QuantumCircuit(QuantumRegister(n, "q"), ClassicalRegister(n, "c"))
    qc.h(range(n))
    perm = list(range(n))
    for layer in range(reps):
        g, be = gammas[layer], betas[layer]
        for pos in range(n):
            if h[perm[pos]]:
                qc.rz(2 * g * h[perm[pos]], pos)
        for step in range(n):
            for pos in range(step % 2, n - 1, 2):
                a, b = perm[pos], perm[pos + 1]
                w = J[min(a, b), max(a, b)]
                qc.cx(pos, pos + 1)                 # RZZ(2 g w) . SWAP in 3 CX
                qc.rz(2 * g * w, pos + 1)
                qc.cx(pos + 1, pos)
                qc.cx(pos, pos + 1)
                perm[pos], perm[pos + 1] = b, a
        qc.rx(2 * be, range(n))
    for pos in range(n):
        qc.measure(pos, perm[pos])                  # clbit index == logical qubit index
    return qc, perm


def best_chain(backend, n, beam=3000):
    """Lowest-total-error simple path of n physical qubits."""
    t = backend.target
    cz = {e: (p.error if p and p.error is not None else 0.01) for e, p in t["cz"].items()}
    ro = {q[0]: (p.error if p and p.error is not None else 0.02) for q, p in t["measure"].items()}
    adj = {}
    for (a, b), e in cz.items():
        adj.setdefault(a, []).append((b, e))
    w = lambda e: -np.log(max(1e-6, 1 - e))
    paths = [([q], w(ro.get(q, 0.02))) for q in range(backend.num_qubits)]
    for _ in range(n - 1):
        nxt = []
        for path, c in paths:
            for b, e in adj.get(path[-1], []):
                if b not in path:
                    nxt.append((path + [b], c + w(e) + w(ro.get(b, 0.02))))
        nxt.sort(key=lambda t: t[1])
        seen, keep = set(), []
        for path, c in nxt:
            key = (path[-1], frozenset(path))
            if key not in seen:
                seen.add(key)
                keep.append((path, c))
            if len(keep) >= beam:
                break
        paths = keep
    return min(paths, key=lambda t: t[1])



def counts_to_dist(bitarray_row, n_states, shots):
    cnt = bitarray_row.get_int_counts()          # always called on ONE row
    d = np.zeros(n_states)
    d[list(cnt.keys())] = np.array(list(cnt.values()), float) / shots
    return d


def bind_matrix(isa, rows, reps):
    """Parameter array ordered by NAME (transpiled circuits sort parameters by name)."""
    rows = np.atleast_2d(np.asarray(rows, float))
    pub = np.zeros_like(rows)
    order = [p.name for p in isa.parameters]
    for i, nm in enumerate([f"b[{k}]" for k in range(reps)] + [f"g[{k}]" for k in range(reps)]):
        pub[:, order.index(nm)] = rows[:, i]
    return pub


class Ledger:
    """Runs jobs, enforces a QPU cap, and logs everything needed to re-derive every number."""

    def __init__(self, sampler, cap_s, dry_devices=None):
        self.sampler, self.cap = sampler, cap_s
        self.dry = dry_devices                # dict key -> jbps_core.Device when DRY_RUN
        self.log, self.qpu, self.jobs, self.shots = [], 0.0, 0, 0

    def run(self, pubs, tag, reserve=0.0):
        """pubs: list of dicts(key, isa, reps, d2q, n_states, rows, shots). ONE job.
        Returns a list (per pub) of lists (per row) of empirical distributions."""
        predicted = sum(c.JOB_FIXED_S / len(pubs) + c.T_SHOT(p["d2q"]) * p["shots"] * len(np.atleast_2d(p["rows"]))
                        for p in pubs)
        if self.qpu + predicted + reserve > self.cap:
            raise BudgetStop(f"{tag}: needs ~{predicted:.1f}s on top of {self.qpu:.1f}s "
                             f"(+{reserve:.1f}s reserved), cap {self.cap:.0f}s")
        t0 = time.time()
        if self.dry is not None:
            out = [self.dry[p["key"]].run(np.atleast_2d(p["rows"]), p["shots"]) for p in pubs]
            usage, metrics, jid = predicted, {}, f"dry-{self.jobs+1}"
        else:
            job = self.sampler.run([(p["isa"], bind_matrix(p["isa"], p["rows"], p["reps"]), p["shots"])
                                    for p in pubs])
            res = job.result()
            out = []
            for p, r in zip(pubs, res):
                ba = r.data.c
                out.append([counts_to_dist(ba[k], p["n_states"], p["shots"])
                            for k in range(len(np.atleast_2d(p["rows"])))])
            jid = job.job_id()
            try:
                usage = float(job.usage())
            except Exception:
                usage = None
            try:
                metrics = job.metrics()
            except Exception:
                metrics = {}
        wall = time.time() - t0
        ok = usage is not None and usage > 0
        if not ok:
            print(f"   !! {tag}: runtime returned no usage; using the Eq. 7 prediction and FLAGGING it")
        self.qpu += usage if ok else predicted
        self.jobs += 1
        self.shots += sum(p["shots"] * len(np.atleast_2d(p["rows"])) for p in pubs)
        self.log.append(dict(
            tag=tag, job=self.jobs, id=jid, t_submit=t0, wall=wall,
            qpu_predicted=predicted, qpu_usage=usage, usage_ok=ok, metrics=_jsonable(metrics),
            pubs=[dict(key=p["key"], shots=p["shots"], rows=np.atleast_2d(p["rows"]).tolist(),
                       counts=[{int(i): int(round(x[i] * p["shots"])) for i in np.nonzero(x)[0]}
                               for x in o])
                  for p, o in zip(pubs, out)]))
        print(f"   job {self.jobs:3d} [{tag:>22s}] {jid}  usage {usage if ok else float('nan'):6.2f}s "
              f"(model {predicted:5.2f})  wall {wall:6.1f}s  total {self.qpu:7.1f}/{self.cap:.0f}s")
        return out


class BudgetStop(Exception):
    pass


def _jsonable(x):
    import json
    try:
        json.dumps(x)
        return x
    except TypeError:
        return json.loads(json.dumps(x, default=str))
