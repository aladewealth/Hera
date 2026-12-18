"""v0.4.2: BC actor with an overhead depth image + proprio (no previous-action dims). CPU JAX / flax.

Inputs
  * state: the 70-dim actor obs (proprioception 58 + contact 12) with the previous-action dims 44-57 REMOVED -> 56
    dims, normalised with a frozen mean/std fitted on the demos (std floor 0.1, gripper dims floor 0.3, as v0.4.1).
  * depth: (64, 64) uint8 overhead height map (env config overhead_depth), scaled to [0, 1].
Network
  * image encoder: conv 16 (5x5, s2) -> conv 32 (3x3, s2) -> conv 32 (3x3, s1), ReLU, then a spatial soft-argmax over
    the 16x16 map (32 keypoints -> 64 coordinates, sub-pixel; good at "where is the plate rim / the sponge") plus the
    global mean of each channel (32) -> 96 image features.
  * MLP 256-256-128 on [state_norm (56), image features (96)] -> 14 means + 14 raw stds (tanh-Gaussian, as v0.4).
Training aug: random shift (pad 4 px by edge replication, random 64x64 crop), Gaussian noise 0.02 on the raw state.

arch "residual" (v0.4.2 main): the bc_noprev actor (Brax MLP 256-256-128, swish, on the 70-dim obs with the
prev-action dims zeroed = the same 56 informative dims, its frozen normaliser) warm-started from its weights, with
the 96 image features added into its first hidden layer through a ZERO-initialised Dense. At init the policy is
exactly bc_noprev; training only has to learn what the image adds (the CPU budget is ~1.5M samples vs 19M for
bc_noprev, which a from-scratch CNN actor did not reach: 0/20 C_rand det at 2.1k steps).
"""
from __future__ import annotations

import numpy as np

PREV_A = slice(44, 58)
KEEP = np.r_[0:44, 58:70]          # 56 dims
GRIP_DIMS_KEPT = (24, 25)          # gripper finger obs (unchanged index: below 44)


def strip_prev(state70):
    return np.asarray(state70)[..., KEEP]


def fit_norm(state56, std_floor=0.1, grip_floor=0.3):
    mean = state56.mean(0).astype(np.float32)
    std = state56.std(0).astype(np.float32)
    f = np.full_like(std, std_floor)
    f[list(GRIP_DIMS_KEPT)] = max(std_floor, grip_floor)
    return dict(mean=mean, std=np.maximum(std, f))


def make_model():
    import flax.linen as nn
    import jax.numpy as jp

    class Encoder(nn.Module):
        @nn.compact
        def __call__(self, img):                    # img (B, H, W, 1) float in [0, 1]
            x = nn.relu(nn.Conv(16, (5, 5), strides=(2, 2))(img))
            x = nn.relu(nn.Conv(32, (3, 3), strides=(2, 2))(x))
            x = nn.Conv(32, (3, 3), strides=(1, 1))(x)
            B, H, W, C = x.shape
            logits = x.reshape(B, H * W, C)
            p = nn.softmax(logits, axis=1)
            ys, xs = jp.meshgrid(jp.linspace(-1, 1, H), jp.linspace(-1, 1, W), indexing="ij")
            kx = jp.einsum("bnc,n->bc", p, xs.reshape(-1))
            ky = jp.einsum("bnc,n->bc", p, ys.reshape(-1))
            g = jp.mean(nn.relu(x), axis=(1, 2))
            return jp.concatenate([kx, ky, g], -1)

    class Actor(nn.Module):
        @nn.compact
        def __call__(self, state_n, img):
            f = Encoder()(img)
            h = jp.concatenate([state_n, f], -1)
            for w in (256, 256, 128):
                h = nn.swish(nn.Dense(w)(h))     # brax's default MLP activation (swish)
            return nn.Dense(28)(h)

    return Actor()


def make_residual_model():
    import flax.linen as nn
    import jax.numpy as jp

    class Enc(nn.Module):
        @nn.compact
        def __call__(self, img):
            x = nn.relu(nn.Conv(16, (5, 5), strides=(2, 2))(img))
            x = nn.relu(nn.Conv(32, (3, 3), strides=(2, 2))(x))
            x = nn.Conv(32, (3, 3), strides=(1, 1))(x)
            B, H, W, C = x.shape
            p = nn.softmax(x.reshape(B, H * W, C), axis=1)
            ys, xs = jp.meshgrid(jp.linspace(-1, 1, H), jp.linspace(-1, 1, W), indexing="ij")
            kx = jp.einsum("bnc,n->bc", p, xs.reshape(-1))
            ky = jp.einsum("bnc,n->bc", p, ys.reshape(-1))
            return jp.concatenate([kx, ky, jp.mean(nn.relu(x), axis=(1, 2))], -1)

    class Residual(nn.Module):
        @nn.compact
        def __call__(self, state_n70, img):
            f = Enc(name="enc")(img)
            h = nn.Dense(256, name="hidden_0")(state_n70) + \
                nn.Dense(256, name="img_in", kernel_init=nn.initializers.zeros)(f)
            h = nn.swish(h)
            h = nn.swish(nn.Dense(256, name="hidden_1")(h))
            h = nn.swish(nn.Dense(128, name="hidden_2")(h))
            return nn.Dense(28, name="hidden_3")(h)

    return Residual()


def residual_from_bc(bc_params_path, key):
    """Init the residual actor; copy bc_noprev's MLP weights + normaliser. Returns (params, norm70)."""
    import pickle
    import jax
    import jax.numpy as jp
    n, pol, _ = pickle.load(open(bc_params_path, "rb"))
    m = make_residual_model()
    p = m.init(key, jp.zeros((1, 70)), jp.zeros((1, 64, 64, 1)))
    p = jax.tree_util.tree_map(lambda x: x, p)
    pp = dict(p["params"])
    for k in ("hidden_0", "hidden_1", "hidden_2", "hidden_3"):
        pp[k] = {kk: jp.asarray(v) for kk, v in pol["params"][k].items()}
    norm = dict(mean=np.asarray(n.mean["state"], np.float32), std=np.asarray(n.std["state"], np.float32),
                arch="residual")
    return {"params": pp}, norm


def random_shift(key, img, pad=4):
    """img (B, H, W, 1) -> same shape, each sample shifted by up to +-pad px (edge padding)."""
    import jax
    import jax.numpy as jp
    B, H, W, C = img.shape
    x = jp.pad(img, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    off = jax.random.randint(key, (B, 2), 0, 2 * pad + 1)

    def crop(im, o):
        return jax.lax.dynamic_slice(im, (o[0], o[1], 0), (H, W, C))
    return jax.vmap(crop)(x, off)


def make_infer(params, norm):
    """Returns mu(obs_dict) -> (loc, std) numpy; caches image features is unnecessary at this size."""
    import jax
    import jax.numpy as jp
    residual = norm.get("arch") == "residual"
    model = make_residual_model() if residual else make_model()
    mean, std = jp.asarray(norm["mean"]), jp.asarray(norm["std"])

    @jax.jit
    def f(s56, img):
        out = model.apply(params, ((s56 - mean) / std)[None], img[None])[0]
        loc, sraw = jp.split(out, 2)
        return loc, jax.nn.softplus(sraw) + 0.001

    def mu(obs):
        s = np.concatenate([obs["proprioception"], obs["contact"]]).astype(np.float32)
        if residual:
            s[PREV_A] = 0.0
        else:
            s = s[KEEP]
        img = obs["overhead_depth"].astype(np.float32) / 255.0
        return f(s, img)
    mu.wants_obs = True
    return mu
