import pytest
import torch

from openjepa.planners import cem
from openjepa.wm import LeWM, goal_cost

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_graph_plan_matches_eager_with_same_seed():
    from openjepa.runtime.cuda_graph import GraphPlanner
    from tests.test_lewm import TINY

    torch.manual_seed(0)
    m = LeWM(TINY).cuda().eval()
    for blk in m.predictor.layers:  # adaLN-zero init makes blocks identity; perturb them
        torch.nn.init.normal_(blk.adaLN_modulation[1].weight, std=0.1)
    obs, goal = torch.randn(2, 1, 1, 3, 28, 28, device="cuda")
    gp = GraphPlanner(m, horizon=4, samples=64, iters=5, elites=8)

    torch.cuda.manual_seed(123)
    g = gp.plan(obs, goal)
    with torch.no_grad():
        z0, zg = m.encode(obs), m.encode(goal)[0, 0]
        nh = torch.zeros(1, 0, 4, device="cuda")
        torch.cuda.manual_seed(123)
        mean = torch.zeros(4, 4, device="cuda")
        e = cem(lambda a: goal_cost(m.rollout(z0, nh, a), zg), 4, 4, samples=64, iters=5,
                elites=8, mean=mean)  # fmt: skip
    torch.testing.assert_close(g, e)

    torch.cuda.manual_seed(7)
    assert not torch.equal(gp.plan(obs, goal), g)  # RNG advances across replays
