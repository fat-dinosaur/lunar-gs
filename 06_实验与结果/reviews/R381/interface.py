"""R381 interface test. Two proposals, one fixed occluder, full 2-D masks."""

from pathlib import Path
import runpy
import numpy as np

base = runpy.run_path(str(Path(__file__).with_name("trial.py")))
ac, rig = base["ac"], base["RIG"]


def test():
    if not __debug__:
        raise RuntimeError("请启用断言")
    screen = ac.Screen(np.c_[[10., 15., 29.], [3., 5.25, 4.5],
                             np.log([[1.25, 1.1], [1.8, 1.6], [1.3, 1.2]])],
                       np.array([3., 4., 5.]), np.array([1., 1.2, 1.]),
                       np.array([[.1, -.1], [-.1, 0.], [.05, .05]]),
                       np.array([.77, .6, .84]), np.array([.36, .58, .85]))
    masks = np.ones((2, rig.height, rig.width), bool)
    samples = ac.Rays.from_images(np.zeros(masks.shape), masks)
    target = screen.x.copy()
    target[[0, 2], 1] = [.25+3., 4.125]
    images = ac.render(screen, target, samples).image.reshape(masks.shape)
    obs = ac.Rays.from_images(images, masks)
    plain = ac.solve(screen, obs, "local", rows=[0, 2])
    outputs = []
    for rho in (.25, .995):
        field = ac.lift(rig, screen, rho, base["lineage"](3))
        initial = {k: v.copy() for k, v in field.items()}
        full, step = ac.update(rig, field, obs, mode="local", rows=[0, 2])
        held, low = ac.update(rig, field, obs, mode="local", rows=[0, 2], budget=8)
        assert all(np.array_equal(initial[k], field[k]) and np.array_equal(held[k], field[k])
                   and np.array_equal(full[k][1], field[k][1]) for k in field)
        outputs.append((full, step, low))

    matrices = []
    for data, out, low in outputs:
        log = out.audit
        x = ac.from_field(rig, data)[0].x
        matrices.append(ac.field.covariance(data["quat"], data["scale"]))
        print(out.tag, "low", low.tag, low.audit["eval"], "error", abs(x-target).max(),
              "flat", abs(x-plain.proposal).max(), "audit", log["eval"], log["screened"],
              log["render_calls"], log["jac_columns"], log["reload_error"])
        print("subsets", log["subsets"], "interaction", log["interaction"])
        assert log["eval"] == log["render_calls"]+log["screened"] <= 60
        assert log["reload_error"] < 1e-8 and len(log["subsets"]) == 3 and log.get("pick") == 3
        assert np.max(abs(x[:, 1]-target[:, 1])) < 1e-4
        assert np.max(abs(x-plain.proposal)) < 1e-8
        assert low.tag == "LIMIT" and low.audit["eval"] <= 8
    delta = abs(outputs[0][1].after.image-outputs[1][1].after.image).max()
    gap = abs(matrices[0]-matrices[1]).max()
    print("same views", delta, "different covariances", gap)
    assert delta < 1e-8 and gap > 1e-6


if __name__ == "__main__":
    test()
