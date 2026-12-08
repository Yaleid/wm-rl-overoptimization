"""Shared helpers for our measurement scripts (draft, to be validated on 11/20-11/22).

Every script is run from inside the RLinf repo with its .venv active:
    cd $PROJ/RLinf && source .venv/bin/activate
    export EMBODIED_PATH=$PROJ/RLinf/examples/embodiment MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
    python $PROJ/scripts/<script>.py ...
"""

import os

import numpy as np

REPO = os.environ.get("RLINF_REPO", os.path.join(os.environ.get("PROJ", "."), "RLinf"))
CONFIG_DIR = os.path.join(REPO, "examples/embodiment/config")
SUITE = "libero_object"
TRIALS_PER_TASK = 50  # reset_state_id = task_id * 50 + trial_id (RLinf convention)


def load_cfg(config_name="wan_libero_object_grpo_openvlaoft", overrides=()):
    """Compose the official Hydra config and resolve it."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    os.environ.setdefault("EMBODIED_PATH", os.path.join(REPO, "examples/embodiment"))
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base="1.1"):
        cfg = compose(config_name=config_name, overrides=list(overrides))
    OmegaConf.resolve(cfg)
    return cfg


def init_libero():
    """Point LIBERO at the installed package (RLinf does the same) and return its modules."""
    from rlinf.envs.sim.libero.libero_env import _init_libero

    _init_libero()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    return benchmark, get_libero_path, OffScreenRenderEnv


def make_libero_env(task_id, size=256, seed=0):
    benchmark, get_libero_path, OffScreenRenderEnv = init_libero()
    suite = benchmark.get_benchmark_dict()[SUITE]()
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=size, camera_widths=size)
    env.seed(seed)
    env.reset()
    return env, task.language, suite.get_task_init_states(task_id)


def libero_image(obs):
    """Same orientation RLinf feeds the policy: agentview rotated 180 degrees."""
    return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])


def settle(env, init_state, steps=15, gripper_open=True):
    """RLinf reset: set the fixed initial state, then `steps` zero actions."""
    env.reset()
    obs = env.set_init_state(init_state)
    act = np.zeros(7)
    if gripper_open:
        act[-1] = -1
    for _ in range(steps):
        obs, _, _, _ = env.step(act)
    return obs


def wrap_rm_prob(rm):
    """Make rm.predict_rew also record the un-rounded success probability.

    RLinf's ResnetRewModel rounds its sigmoid output to 0/1 (so the env's 0.9
    success threshold is effectively p >= 0.5). RQ3 needs the probability itself.
    Returns a list; each predict_rew call appends a flat CPU tensor of probabilities.
    """
    import torch

    store = []
    orig = rm.predict_rew

    def predict_rew(obs, *args, **kw):
        out = orig(obs, *args, **kw)
        net = getattr(rm, "net", None)
        if net is not None:
            with torch.no_grad():
                p = net(obs.clamp(-1.0, 1.0).to(dtype=torch.float32))
        else:  # unknown reward model: keep whatever it returns
            p = out
        store.append(p.detach().float().reshape(-1).cpu())
        return out

    rm.predict_rew = predict_rew
    return store


def frames_to_rm_input(frames_uint8):
    """[N, H, W, 3] uint8 (policy orientation) -> [N, 3, H, W] float in [-1, 1], as the WM feeds the RM."""
    import torch

    x = torch.from_numpy(np.ascontiguousarray(np.stack(frames_uint8))).permute(0, 3, 1, 2)
    return x.float() / 127.5 - 1.0


def save_video(path, frames, fps=10):
    import imageio

    imageio.mimwrite(path, [np.asarray(f, dtype=np.uint8) for f in frames], fps=fps)
