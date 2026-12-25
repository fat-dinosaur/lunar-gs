"""Audit original, uninstrumented learned-material baselines on development inputs."""
from family import Family, GSD
from framework import PLAN, base
from run import digest
from summarize import checked


def parity():
    _, starts, data, _, _ = checked("dev")
    count = cases = 0
    for seed in PLAN["scenes"]["dev"]:
        family = Family(seed)
        for rough in PLAN["scenes"]["roughness"]:
            for shape in PLAN["scenes"]["shape"]:
                frames, _ = family.photos(rough, shape)
                for phase, images in frames.items():
                    case = f"{seed}-{rough}-{shape}-{phase}"
                    initial = starts[case]
                    assert digest(images) == initial["images"]
                    cases += 1
                    for method, mode in (("pull", "pull"), ("layers", "gs")):
                        original = base.Scene(images, 20.)
                        assert digest(original.z0.numpy()*GSD) == initial["z0"]
                        assert digest(original.c0.numpy()) == initial["gray0"]
                        rows = [data[case, "learn", method, read] for read in ("equal", "s25", "s100")]
                        steps = sorted({int(row["step"]) for row in rows} - {0})
                        predictions = original.fit(mode, 0, True, True, 0, 0, checkpoints=tuple(steps))
                        for row in rows:
                            step = int(row["step"])
                            actual = digest(predictions[step]) if step else initial["z0"]
                            if actual != row["sha256"]:
                                raise ValueError((case, method, step))
                            count += 1
    assert count == 96 and cases == 16
    print(f"dev: {cases} pairs, 2 native branches, {count} identical readouts")


if __name__ == "__main__":
    parity()
