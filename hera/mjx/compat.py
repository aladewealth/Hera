"""Compatibility shims between Brax 0.14.x and newer JAX (tested: jax 0.12.1, brax 0.14.2).

JAX >= 0.10 turned ``jax.device_put_replicated`` into an AttributeError; Brax's PPO still calls it. The shim
reproduces it with ``jax.device_put`` and a 1-D NamedSharding, so each device holds a (1, ...) shard (which Brax's
``_unpmap`` reads back via ``addressable_shards[0].data.squeeze(0)``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np


def _device_put_replicated(x, devices):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec
    devices = list(devices)
    mesh = Mesh(np.array(devices), ("d",))
    sh = NamedSharding(mesh, PartitionSpec("d"))

    def f(a):
        a = jnp.asarray(a)
        return jax.device_put(jnp.broadcast_to(a[None], (len(devices),) + a.shape), sh)

    return jax.tree_util.tree_map(f, x)


def apply():
    try:
        jax.device_put_replicated  # noqa: B018
        return False
    except AttributeError:
        jax.device_put_replicated = _device_put_replicated
        return True


PATCHED = apply()


# ------------------------------------------------------------------------------------------------------------------
# v0.4.2: MJX plane-cylinder contact fix (mujoco-mjx 4.1.0).
# mjx's plane_cylinder takes the in-disk direction towards the plane from vec = axis * (n . axis) - n and only falls
# back to the cylinder's x-axis when |vec| < 1e-12. For a disk lying flat, |vec| is float32 round-off (~1e-8), so the
# "normalised" vec points in an arbitrary direction that can be almost along the plane normal; the first contact is
# then placed half a radius *inside* the table (-77.5 mm for the 15.5 cm plate) and the solver throws the plate up.
# Seen on ~1/3 of C_rand resets (random yaw changes the round-off); CPU MuJoCo does not do this. The fix uses the
# x-axis fallback below |vec| < 1e-4 (tilt < 1e-4 rad, i.e. < 0.016 mm of rim height on this plate).
PLANE_CYL_EPS = 1e-4


def _make_plane_cylinder():
    from mujoco.mjx._src import math
    from mujoco.mjx._src.collision_primitive import collider

    @collider(ncon=3)
    def plane_cylinder_fixed(plane, cylinder):
        n = plane.mat[:, 2]
        axis = cylinder.mat[:, 2]
        prjaxis = jnp.dot(n, axis)
        sign = -math.sign(prjaxis)
        axis, prjaxis = axis * sign, prjaxis * sign
        dist0 = jnp.dot(cylinder.pos - plane.pos, n)
        vec = axis * prjaxis - n
        len_ = math.norm(vec)
        vec = jnp.where(len_ < PLANE_CYL_EPS, cylinder.mat[:, 0] * cylinder.size[0],
                        math.safe_div(vec, len_) * cylinder.size[0])
        prjvec = jnp.dot(vec, n)
        axis *= cylinder.size[1]
        prjaxis *= cylinder.size[1]
        prjvec1 = -prjvec * 0.5
        vec1 = math.normalize(jnp.cross(vec, axis)) * cylinder.size[0]
        vec1 *= jnp.sqrt(3.0) * 0.5
        d1 = dist0 + prjaxis + prjvec
        d2 = dist0 + prjaxis + prjvec1
        dist = jnp.array([d1, d2, d2])
        pos = (cylinder.pos + axis + jnp.array([vec - n * d1 * 0.5, vec1 + vec * -0.5 - n * d2 * 0.5,
                                                -vec1 + vec * -0.5 - n * d2 * 0.5]))
        cond = jnp.abs(prjaxis) < 1e-3
        d3 = dist0 - prjaxis + prjvec
        dist = jnp.where(cond, dist.at[1].set(d3), dist)
        pos = jnp.where(cond, pos.at[1].set(cylinder.pos + vec - axis - n * d3 * 0.5), pos)
        frame = jnp.stack([math.make_frame(n)] * 3, axis=0)
        return dist, pos, frame

    return plane_cylinder_fixed


def apply_plane_cylinder_fix():
    try:
        from mujoco.mjx._src import collision_driver as cd
        from mujoco.mjx._src.types import GeomType
    except Exception:                                    # mjx not installed / layout changed: nothing to patch
        return False
    key = (GeomType.PLANE, GeomType.CYLINDER)
    if key not in cd._COLLISION_FUNC:
        return False
    if getattr(cd._COLLISION_FUNC[key], "_hera_fixed", False):
        return True
    f = _make_plane_cylinder()
    f._hera_fixed = True
    cd._COLLISION_FUNC[key] = f
    return True


PLANE_CYLINDER_FIXED = apply_plane_cylinder_fix()
