"""G1-(5): Mellinger numpy (xsim_core) vs Crazyflow JAX, float64. In ra JSON {hàm: max rel err}."""
import json
import os

os.environ.setdefault("SCIPY_ARRAY_API", "1")

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np


def main(n=200):
    from crazyflow.control.core import load_fn_params
    from crazyflow.control.mellinger import control as C
    from crazyflow.drones import Drone

    from xsim_core.controllers import mellinger as M

    rng = np.random.default_rng(1)
    P = lambda fn: {k: jnp.asarray(v, dtype=jnp.float64) for k, v in load_fn_params(fn, Drone.cf2x_L250).items()}
    p_s2a, p_a2ft, p_br, p_mix = P(C.state2attitude), P(C.attitude2force_torque), P(C.body_rate2force_torque), P(C.force_torque2rotor_vel)
    npy = lambda d: {k: np.asarray(v, dtype=float) for k, v in d.items()}
    rel = lambda a, b: float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float)) / (np.abs(np.asarray(b, float)) + 1e-9)))
    err = {"state2attitude": 0.0, "attitude2force_torque": 0.0, "body_rate2force_torque": 0.0, "force_torque2rotor_vel": 0.0}
    from scipy.spatial.transform import Rotation as R
    for _ in range(n):
        pos, vel = rng.uniform(-1, 1, 3), rng.uniform(-1, 1, 3)
        quat = R.from_euler("xyz", rng.uniform(-0.5, 0.5, 3)).as_quat()
        cmd = np.concatenate([rng.uniform(-1, 1, 9), R.from_euler("z", rng.uniform(-3, 3)).as_quat(), np.zeros(3)])
        ie = rng.uniform(-0.1, 0.1, 3)
        a_j, i_j = C.state2attitude(jnp.asarray(pos), jnp.asarray(quat), jnp.asarray(vel), jnp.asarray(cmd), jnp.asarray(ie), 100, **p_s2a)
        a_n, i_n = M.state2attitude(pos, quat, vel, cmd, ie, 100, **npy(p_s2a))
        err["state2attitude"] = max(err["state2attitude"], rel(a_n, a_j), rel(i_n, i_j))
        w, wp, ri = rng.uniform(-3, 3, 3), rng.uniform(-3, 3, 3), rng.uniform(-0.5, 0.5, 3)
        att = np.concatenate([rng.uniform(-0.4, 0.4, 3), [rng.uniform(0.2, 0.4)]])
        fj, tj, rj = C.attitude2force_torque(jnp.asarray(quat), jnp.asarray(w), jnp.asarray(att), jnp.asarray(wp), jnp.asarray(ri), 500, **p_a2ft)
        fn, tn, rn = M.attitude2force_torque(quat, w, att, wp, ri, 500, **npy(p_a2ft))
        err["attitude2force_torque"] = max(err["attitude2force_torque"], rel(fn, fj), rel(tn, tj), rel(rn, rj))
        rc, rcp = np.concatenate([rng.uniform(-3, 3, 3), [0.3]]), np.concatenate([rng.uniform(-3, 3, 3), [0.3]])
        fj, tj, rj = C.body_rate2force_torque(jnp.asarray(quat), jnp.asarray(w), jnp.asarray(rc), jnp.asarray(wp), jnp.asarray(rcp), jnp.asarray(ri), 500, **p_br)
        fn, tn, rn = M.body_rate2force_torque(quat, w, rc, wp, rcp, ri, 500, **npy(p_br))
        err["body_rate2force_torque"] = max(err["body_rate2force_torque"], rel(fn, fj), rel(tn, tj), rel(rn, rj))
        F, T = np.array([rng.uniform(0.25, 0.45)]), rng.uniform(-2e-3, 2e-3, 3)
        uj = C.force_torque2rotor_vel(jnp.asarray(F), jnp.asarray(T), **p_mix)
        un = M.force_torque2rotor_vel(F, T, **npy(p_mix))
        err["force_torque2rotor_vel"] = max(err["force_torque2rotor_vel"], rel(un, uj))
    print(json.dumps(err))


if __name__ == "__main__":
    main()
