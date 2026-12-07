"""Every measured curve and display-only failure marker must remain visible."""
from types import SimpleNamespace

import numpy as np
import pytest

from dvlt.evaluation import paper


@pytest.mark.parametrize('with_boundary', [False, True])
def test_profile_axes_include_later_models_and_boundary_markers(with_boundary):
    names = list(paper.BASELINES) + [paper.model_id(c, r) for c, r, *_ in paper.TIERS.values()]
    data = SimpleNamespace(profile={}, capacity={})
    for index, name in enumerate(names):
        data.profile[name] = {
            views: dict(status='ok', runtime_s=(index+1)*views/10,
                        runtime_std_s=0.01, peak_allocated_gib=(index+1)*views/200)
            for views in (100, 200, 500, 750, 1000)
        }
        data.capacity[name] = dict(last_success_views=1000, first_failure_views=None, right_censored=True)
    if with_boundary:
        name = names[-1]
        data.profile[name][1000] = dict(status='oom')
        data.capacity[name] = dict(last_success_views=750, first_failure_views=1000,
                                   failure_type='oom', right_censored=False)
    fig, _ = paper._profile_figure(data)
    try:
        for axis in fig.axes:
            lo, hi = axis.get_ylim()
            values = np.concatenate([np.asarray(line.get_ydata(), dtype=float) for line in axis.lines])
            values = values[np.isfinite(values)]
            assert lo == 0
            assert max(values) < hi
    finally:
        paper.plt.close(fig)
