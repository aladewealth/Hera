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
