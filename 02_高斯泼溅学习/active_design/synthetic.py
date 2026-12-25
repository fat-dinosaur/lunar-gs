"""独立合成前向模型。此文件知道场景，ranking.py 不依赖此文件。"""

from dataclasses import dataclass

import numpy as np

from ranking import grid


def polar(radius, angle):
    return np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=-1)


@dataclass
class Appearance:
    family: str
    phase: float
    orientation: float
    width: float

    def __call__(self, x, y):
        """参考光下沿正射方向的无噪亮度。函数在采样窗外也有定义。"""
        cx, cy = np.cos(self.phase), np.sin(self.phase)
        bell = np.exp(-0.5 * ((x - cx)**2 + (y - cy)**2) / self.width**2)
        u = x * np.cos(self.orientation) + y * np.sin(self.orientation)
        v = y * np.cos(self.orientation) - x * np.sin(self.orientation)
        if self.family == "bright":
            return 0.20 + 0.45 * bell
        if self.family == "dark":
            return 0.64 - 0.42 * bell
        if self.family == "stripes":
            return 0.43 + 0.16 * np.cos(0.69 * u + self.phase)
        if self.family == "mixed":
            return (0.43 + 0.105 * np.cos(0.72 * u + self.phase)
                    + 0.07 * np.sin(0.50 * v - self.phase) - 0.08 * bell)
        if self.family == "plain":
            return 0.43 + np.zeros_like(x)
        raise ValueError(self.family)


@dataclass
class Scene:
    appearance: Appearance
    guide: np.ndarray
    anchor: np.ndarray
    cameras: np.ndarray
    sun_delta: np.ndarray
    pose: tuple
    gain: float
    offset: float
    off_grid: np.ndarray
    secret_index: int
    future_noise: np.ndarray


def scene(config, trial):
    rng = np.random.default_rng([config["seed"], trial])
    n = config["candidate_count"]
    bank = config["templates_xy_width_m"]
    half = config["grid_half_m"]
    appear = Appearance(rng.choice(config["textures"]), *rng.uniform(0, 2*np.pi, 2),
                        rng.uniform(3.3, 6.0))
    x, y = grid(half + config["pad_m"])
    first = appear(x, y) + rng.normal(0, config["sigma_ref"], x.shape)
    w = rng.normal(0, config["sigma_ref"], x.shape)
    cameras = polar(rng.uniform(*config["camera_tangent_range"], n),
                    rng.uniform(0, 2*np.pi, n))
    sun_delta = polar(rng.uniform(*config["sun_delta_range"], n),
                      rng.uniform(0, 2*np.pi, n))
    dx, dy = config["max_shift_m"] * rng.uniform(-1, 1, 2)
    pose = (dx, dy, config["max_roll_rad"] * rng.uniform(-1, 1))
    gain = 1 + config["max_gain_deviation"] * rng.uniform(-1, 1)
    offset = config["max_offset"] * rng.uniform(-1, 1)
    # 偏离设定的形状。五个中心在随机旋转的同一个圆上，椭圆轴平行坐标轴。
    phi = rng.uniform(0, 2*np.pi) + 2*np.pi*np.arange(len(bank))/len(bank)
    centers = polar(rng.uniform(2.6, 4.2), phi)
    off_grid = np.column_stack((centers, np.tile([3.3, 5.2], (len(bank), 1))))
    noise = rng.normal(0, config["sigma_new"], (n, (2*half + 1)**2))
    return Scene(appear, first+w, first-w, cameras, sun_delta, pose, gain, offset,
                 off_grid, rng.integers(len(bank)), noise)


def bump(x, y, shapes):
    """返回连续高斯凹陷的正幅形状及空间导数，末轴为位置采样。"""
    cx, cy, wx, wy = shapes.T[:, :, None]
    fx = (x - cx) / wx**2
    fy = (y - cy) / wy**2
    f = np.exp(-0.5 * ((x - cx)*fx + (y - cy)*fy))
    return f, -fx*f, -fy*f


def render(appearance, half, shapes, depth, cameras, sun0, sun_delta,
           pose=(0., 0., 0.), false_relief=0., material=None):
    """独立求逆几何，不代入排序器的一阶导数。输出 [相机, 形状, 像素]。

    观测格点 x 受相对配准平移和旋转后为 q。场景点 u 满足 q=u+a t f(u)。
    非 Lambert 压力试验可叠加与坡度相似的方向性反射项。
    """
    x, y = [v.ravel() for v in grid(half)]
    dx, dy, roll = pose
    qx = x*np.cos(roll) - y*np.sin(roll) + dx
    qy = y*np.cos(roll) + x*np.sin(roll) + dy
    tx, ty = cameras.T[:, :, None, None]
    sx, sy = sun_delta.T[:, :, None, None]
    lower_width = np.min(shapes[:, 2:])
    slope = abs(depth) * np.exp(-0.5) / lower_width
    # 统一的充分条件保证反投影单值且不落入几何阴影。
    if slope * np.linalg.norm(cameras, axis=1).max() >= 1:
        raise ValueError("non-injective warp possible")
    if slope * np.linalg.norm(np.vstack((sun0, sun0+sun_delta)), axis=1).max() >= 1:
        raise ValueError("shadow possible")
    u, v = qx, qy
    if depth != 0:
        for _ in range(16):
            f = bump(u, v, shapes)[0]
            un, vn = qx - depth * tx*f, qy - depth * ty*f
            step = max(np.max(abs(un-u)), np.max(abs(vn-v)))
            u, v = un, vn
            if step < 1e-10:
                break
    f, fx, fy = bump(u, v, shapes)
    residual = max(np.max(abs(u + depth*tx*f - qx)), np.max(abs(v + depth*ty*f - qy)))
    if residual > 1e-10:
        raise ArithmeticError("inverse warp did not converge")
    # 先构造物理反照率，再计算另一方向的光度。
    area = np.sqrt(1 + depth**2*(fx**2 + fy**2))
    factor = 1 + depth*(sun0[0]*fx + sun0[1]*fy)
    rho = appearance(u, v)*area/factor
    if not (np.all((rho >= 0) & (rho <= 1)) and np.all(factor > 0)):
        raise ValueError("infeasible albedo")
    predicted = rho*(1 + depth*((sun0[0]+sx)*fx + (sun0[1]+sy)*fy))/area
    if false_relief:
        _, gx, gy = bump(u, v, material)
        predicted *= 1 + false_relief*(sx*gx + sy*gy)
    return predicted


def bank(config):
    x, y, width = np.asarray(config["templates_xy_width_m"]).T
    return np.column_stack((x, y, width, width))


def forward(scene_data, condition, config):
    free = condition != "locked"
    delta = (np.zeros_like(scene_data.sun_delta) if condition == "fixed_sun"
             else scene_data.sun_delta)
    shapes = scene_data.off_grid if condition == "off_grid" else bank(config)
    args = dict(appearance=scene_data.appearance, half=config["grid_half_m"],
                cameras=scene_data.cameras, sun0=np.array(config["reference_sun"]),
                sun_delta=delta, pose=scene_data.pose if free else (0., 0., 0.),
                false_relief=(config["false_relief_m"]
                              if condition in ("directional", "off_material") else 0.),
                material=scene_data.off_grid[:1] if condition == "off_material" else bank(config)[:1])
    flat = render(shapes=shapes[:1], depth=0, **args)
    pit = render(shapes=shapes, depth=config["depth_m"], **args)
    return (scene_data.gain*flat + scene_data.offset,
            scene_data.gain*pit + scene_data.offset)
