#!/usr/bin/env python3
"""Spurious Shift methods stay comparable: safety passes add no BatchNorm updates under any CLFAIR_BN_MODE,
every method trains and predicts, safety controls fail closed, check_config_manifest matches tune.py, every
ablation arm builds, and the post-Adam projection matches a slow SLSQP reference, is idempotent and passes the step check."""
import ast
import inspect
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "spurious"))  # run_ablations, tune
sys.path.insert(0, str(ROOT / "evaluation"))  # check_config_manifest
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from clea.spurious import step_projection as sp  # noqa: E402
import run_ablations, tune  # noqa: E401, E402
from check_config_manifest import MAPPINGS  # noqa: E402
from clea.spurious.baselines_fairness import FAIRL, GroupDRO  # noqa: E402
from clea.spurious.baselines_neural import AGEM, DERpp, Finetune, JointRetrain  # noqa: E402
from clea.spurious.data import get_spurious_tasks  # noqa: E402
from clea.spurious.derpp_penalty import DERppPenalty  # noqa: E402
from clea.spurious.fairderpp import FairDERpp  # noqa: E402
from clea.spurious.fairgem import FAIRGEM  # noqa: E402
from clea.spurious.fsw import FSW  # noqa: E402
from clea.spurious.model import MLP, batchnorm_eval  # noqa: E402
from clea.safety import conditional_disparity  # noqa: E402

METHODS = {"joint_retrain": JointRetrain, "finetune": Finetune, "agem": AGEM, "der_pp": DERpp,
           "group_dro": GroupDRO, "fairl": FAIRL, "fsw": FSW, "fair_gem": FAIRGEM,
           "fair_derpp": FairDERpp, "derpp_penalty": DERppPenalty}
GROUP_BLIND = ("joint_retrain", "finetune")
failures: list[str] = []


def check(ok: bool, message: str) -> None:
    if not ok:
        failures.append(message)


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    return False


def batchnorms(model) -> list:
    return [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]


def aux_pass_moves_stats(mode: str | None, training: bool = True) -> bool:
    """True if one auxiliary forward and backward under batchnorm_eval moves running statistics."""
    os.environ.pop("CLFAIR_BN_MODE", None)
    os.environ.update({} if mode is None else {"CLFAIR_BN_MODE": mode})
    model = MLP(16).train(training)
    model(torch.randn(64, 16))
    before = [(b.running_mean.clone(), int(b.num_batches_tracked)) for b in batchnorms(model)]
    with batchnorm_eval(model):
        model(torch.randn(64, 16)).sum().backward()
    check(all(b.training == training for b in batchnorms(model)), f"{mode}: BatchNorm mode not restored")
    return any(not torch.equal(b.running_mean, m) or int(b.num_batches_tracked) != n
               for b, (m, n) in zip(batchnorms(model), before))


def check_batchnorm(X, y, s) -> None:
    for mode, training, moves in ((None, True, False), ("freeze", True, False), ("eval", True, False),
                                  ("legacy", True, True), (None, False, False)):
        check(aux_pass_moves_stats(mode, training) == moves, f"CLFAIR_BN_MODE={mode}, train={training}: moved != {moves}")
    check(raises(lambda: aux_pass_moves_stats("frozen"), SystemExit), "CLFAIR_BN_MODE=frozen was accepted")
    os.environ.pop("CLFAIR_BN_MODE", None)
    for kind, cls in (("batch", torch.nn.BatchNorm1d), ("layer", torch.nn.LayerNorm), ("none", torch.nn.Identity)):
        os.environ["CLFAIR_NORM"] = kind
        check(sum(isinstance(m, cls) for m in MLP(16).modules()) == 2, f"CLFAIR_NORM={kind}: not two {cls.__name__}")
    os.environ.pop("CLFAIR_NORM")
    updates = {}
    for name in ("agem", "fair_gem", "der_pp", "fair_derpp", "derpp_penalty"):
        obj = METHODS[name](X.shape[1])
        obj.remember(X, y, s)  # so the memory pass runs
        before = int(batchnorms(obj.model)[0].num_batches_tracked)
        obj.train_task(X, y, s, epochs=1)
        updates[name] = int(batchnorms(obj.model)[0].num_batches_tracked) - before
    check(updates["agem"] == updates["fair_gem"] and updates["der_pp"] == updates["fair_derpp"]
          == updates["derpp_penalty"], f"BatchNorm updates per epoch differ: {updates}")


def check_methods(tasks) -> None:
    for name, cls in METHODS.items():
        obj = cls(tasks[0]["X_train"].shape[1])
        for X, y, s in ((t["X_train"][:256], t["y_train"][:256], t["s_train"][:256]) for t in tasks[:2]):
            obj.train_task(*((X, y) if name in GROUP_BLIND else (X, y, s)), epochs=1)
            getattr(obj, "remember", lambda *a: None)(X, y, s)
        check(obj.predict(tasks[0]["X_test"][:64]).shape == (64,), f"{name}: predict shape")


def check_controls() -> None:
    losses = torch.tensor([1.0, 1.0, 3.0, 3.0, 2.0, 2.0, 6.0, 6.0, 10.0], requires_grad=True)
    gap, n_labels = conditional_disparity(losses, torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2]),
                                          torch.tensor([0, 0, 1, 1, 0, 0, 1, 1, 0]))
    gap.backward()
    check(n_labels == 2 and torch.isclose(gap, torch.tensor(3.0)) and losses.grad[-1] == 0,
          "conditional disparity must average the estimable label cells only")
    for cls in (FAIRGEM, FairDERpp):
        check(cls(16, disparity_mode="conditional").disparity_mode == "conditional"
              and inspect.signature(cls).parameters["disparity_mode"].default == "unconditional",
              f"{cls.__name__}: disparity mode not kept, or the released one is not the default")
    check(all(raises(bad, ValueError) for bad in (lambda: FAIRGEM(16, disparity_mode="typo"), lambda: FAIRGEM(
        16, proj_iters=0), lambda: FairDERpp(16, disparity_mode="typo"))), "an invalid safety setting was accepted")
    studies = {name: keys for name, _fn, keys in tune.STUDIES}
    check(all(studies.get(name) == keys for name, keys in MAPPINGS["spurious"].items()),
          "check_config_manifest.MAPPINGS disagrees with tune.py's studies")
    arms = {k.value for node in ast.walk(ast.parse(inspect.getsource(run_ablations._make_variants)))
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Dict) for k in node.value.keys}
    check(arms == set(run_ablations.VARIANTS), f"ablation constructors != VARIANTS: {arms ^ set(run_ablations.VARIANTS)}")


def reference_cone(v, axis, kappa):
    a = axis / np.linalg.norm(axis)
    cons = {"type": "ineq", "fun": lambda u: u @ a - kappa * np.linalg.norm(u)}
    fits = (minimize(lambda u: np.sum((u - v) ** 2), x0, constraints=[cons], method="SLSQP",
                     options={"ftol": 1e-12, "maxiter": 500}) for x0 in (a, v, np.zeros_like(v) + 1e-3))
    return min(fits, key=lambda r: r.fun if r.success else np.inf).x


def adamw_with_grad(g):
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1, bias=False)
    model.weight.grad = g.view_as(model.weight).clone()
    return model, torch.optim.AdamW(model.parameters(), lr=0.1, weight_decay=0.01)


def check_projection() -> None:
    rng = np.random.default_rng(0)
    for i in range(40):
        v, axis, kappa = rng.normal(size=6), rng.normal(size=6), float(rng.uniform(0.05, 0.9))
        got = sp.project_cone(torch.tensor(v), torch.tensor(axis), kappa)
        check(np.linalg.norm(got.numpy() - reference_cone(v, axis, kappa)) <= 1e-4 * max(1.0, np.linalg.norm(v))
              and (sp.project_cone(got, torch.tensor(axis), kappa) - got).norm() <= 1e-9,
              f"cone case {i}: not the nearest point, or not idempotent")
    a, inside = torch.tensor([1.0, 0.0, 0.0]), torch.tensor([2.0, 0.1, 0.0])
    check(torch.equal(sp.project_cone(inside, a, 0.5), inside)
          and sp.project_cone(torch.tensor([-1.0, 0.1, 0.0]), a, 0.5).abs().max() == 0,
          "a point in the cone moved, or a polar point did not map to 0")
    g = torch.tensor([1.0, -2.0, 0.5])
    (plain, opt), (proj, opt2), (model, opt3) = adamw_with_grad(g), adamw_with_grad(g), adamw_with_grad(g)
    opt.step()
    sp.apply_projected_step(proj, opt2, g, g_safety=g, g_mem=None, eps=1e-6, cycles=15)
    check(torch.equal(plain.weight, proj.weight), "a step already in the cone was rewritten")
    sink = {"cos_update": [], "safety_ok": [], "mem_ok": []}
    # AdamW's sign-like step is nearly orthogonal to the safety direction, so it violates the cone.
    sp.apply_projected_step(model, opt3, g, g_safety=torch.tensor([0.0, 0.0, 1.0]),
                            g_mem=torch.tensor([1.0, 0.0, 0.0]), eps=0.5, cycles=15, sink=sink)
    check(sink["safety_ok"] == [True], f"the projected step failed the step check: {sink}")


def main() -> int:
    check_projection()
    torch.manual_seed(0)
    tasks, _ = get_spurious_tasks(seed=42)
    check_batchnorm(*(tasks[0][k][:256] for k in ("X_train", "y_train", "s_train")))
    check_methods(tasks)
    check_controls()
    print("\n".join(failures) or "PASS: Spurious Shift method invariants hold")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
