import os
from collections import OrderedDict

import gym
import numpy as np

import mujoco

from gym import spaces
from gym.utils import seeding

from metamorph.config import cfg
from metamorph.utils import exception as exu, model
from metamorph.utils import file as fu
from metamorph.utils import spaces as spu
from metamorph.utils import sample as su
from metamorph.utils import xml as xu
from metamorph.envs.modules.agent import create_agent_xml


DEFAULT_SIZE = 1024
DEFAULT_CAMERA_CONFIG = {
    "trackbodyid": 2,
    "distance": 3.0,
    "lookat": np.array((0.0, 0.0, 1.15)),
    "elevation": -20.0,
}


class UnimalEnv(gym.Env):
    """Superclass for all Unimal tasks."""

    def __init__(self, xml_str, unimal_id):
        self.frame_skip = 4
        self.unimal_id = unimal_id

        self.viewer = None
        self.renderer = None

        self.xml_str = xml_str
        self.xml_variants = None

        self.metadata = {
            "render.modes": ["human", "rgb_array", "depth_array"],
            "unimal_id": unimal_id,
            "markers": [],
            "metadata": self._load_unimal_metadata(),
            "mirrored": False,
        }
        self.observation_space = None
        self.model, self.data = None, None
        self.module_classes = []
        self.modules = OrderedDict()
        self.seed()
        self.unimal_xmls = self._load_all_unimals()

    def _load_all_unimals(self):
        dir_path = os.path.join(cfg.ENV.WALKER_DIR, "xml")
        xml_paths = [
            os.path.join(dir_path, "{}.xml".format(walker_name))
            for walker_name in cfg.ENV.WALKERS
        ]
        return [create_agent_xml(path) for path in xml_paths]

    def _load_unimal_metadata(self):
        path = os.path.join(cfg.ENV.WALKER_DIR, "metadata", "{}.json".format(self.unimal_id))
        return fu.load_json(path)

    def add_module(self, cname):
        self.module_classes.append(cname)

    def _init_modules(self):
        self.modules = OrderedDict()
        for cname in self.module_classes:
            module = cname()
            name_str = module.__class__.__name__
            self.modules[name_str] = module
            self.modules[name_str].np_random = self.np_random

    def _get_obs(self):
        obs = {}
        for _, module in self.modules.items():
            obs.update(module.observation_step(self, self.model, self.data))
        return obs

    def _get_model_and_data(self):
        xml_str = self.xml_str

        root, tree = xu.etree_from_xml(xml_str, ispath=False)
        self._init_modules()
        # Modify the xml
        for _, module in self.modules.items():
            module.modify_xml_step(self, root, tree)

        xml_str = xu.etree_to_str(root)
        # CPU MuJoCo model and data
        model = mujoco.MjModel.from_xml_string(xml_str)
        # Update module fields which require sim
        for _, module in self.modules.items():
            module.modify_sim_step(self, model)
        data = mujoco.MjData(model)
        return model, data

    def update(self, unimal_id, idx):
        self.metadata["unimal_id"] = unimal_id
        self.metadata["agent_idx"] = idx
        self.unimal_id = unimal_id
        self.metadata["mirrored"] = su.sample_from_list(
            [True, False], self.np_random
        )
        self.xml_str = self.unimal_xmls[idx]

    ###########################################################################
    # Functions to setup env attributes
    ###########################################################################

    @property
    def dt(self):
        return self.model.opt.timestep * self.frame_skip

    def _set_action_space(self):
        bounds = self.model.actuator_ctrlrange.copy().astype(np.float32)
        low, high = bounds.T
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        return self.action_space

    def seed(self, seed=None):
        if isinstance(seed, list):
            seed = seed[0]
        self.np_random, seed = seeding.np_random(seed)
        return [seed]

    ###########################################################################
    # Common rewards and costs
    ###########################################################################
    def control_cost(self, action):
        control_cost = cfg.ENV.CTRL_COST_WEIGHT * np.sum(np.square(action))
        return control_cost

    def calculate_energy(self):
        if cfg.HFIELD.DIM == 1:
            torque = self.data.qfrc_actuator[3:]
        else:
            torque = self.data.qfrc_actuator[1:]
        return int(np.sum(np.absolute(torque)))

    ###########################################################################
    # Reset sim
    ###########################################################################
    def reset(self):
        if self.model is None or cfg.ENV.NEW_SIM_ON_RESET:
            self.model, self.data = self._get_model_and_data()
        else:
            self.data = mujoco.MjData(self.model)
        self.step_count = 0

        obs = self.reset_model()
        self._set_action_space()
        # This is just a temp initialization, the final obs space will depend
        # on SelectKeysWrapper
        self.observation_space = spu.convert_obs_to_space(obs)
        self.metadata["video.frames_per_second"] = int(np.round(1.0 / self.dt))
        return obs

    def reset_model(self):
        noise_low = -cfg.ENV.RESET_NOISE_SCALE
        noise_high = cfg.ENV.RESET_NOISE_SCALE

        init_qpos = self.data.qpos.ravel().copy()
        init_qvel = self.data.qvel.ravel().copy()

        qpos_idx = self.modules["Agent"].agent_qpos_idxs
        qvel_idx = self.modules["Agent"].agent_qvel_idxs

        init_qpos[qpos_idx] = init_qpos[qpos_idx] + self.np_random.uniform(
            low=noise_low, high=noise_high, size=len(qpos_idx)
        )
        init_qvel[qvel_idx] = init_qvel[qvel_idx] + self.np_random.uniform(
            low=noise_low, high=noise_high, size=len(qvel_idx)
        )

        self.set_state(init_qpos, init_qvel)

        observation = self._get_obs()
        return observation

    def set_state(self, qpos, qvel):
        assert qpos.shape == (self.model.nq,)
        assert qvel.shape == (self.model.nv,)
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        mujoco.mj_forward(self.model, self.data)

    ###########################################################################
    # MjStep
    ###########################################################################

    def do_simulation(self, ctrl):
        self.step_count += 1
        self.data.ctrl[:] = ctrl
        for _ in range(self.frame_skip):
            try:
                mujoco.mj_step(self.model, self.data)
            except Exception as e:
                uid = self.metadata["unimal_id"]
                if cfg.EXIT_ON_MJ_STEP_EXCEPTION:
                    exu.handle_exception(
                        e, "ERROR in MjStep: {}".format(uid), unimal_id=uid
                    )
                print("ERROR in MjStep: {}".format(uid))
                return True
        return False

    ###########################################################################
    # Viewing and rendering methods
    ###########################################################################

    def render(
        self,
        mode="human",
        width=DEFAULT_SIZE,
        height=DEFAULT_SIZE,
        camera_id=None,
        camera_name=None,
    ):
        if self.model is None or self.data is None:
            raise RuntimeError("The MuJoCo model has not been initialized.")

        if camera_id is not None and camera_name is not None:
            raise ValueError(
                "Both `camera_id` and `camera_name` cannot be"
                " specified at the same time."
            )

        if camera_name is not None:
            camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
            if camera_id == -1:
                raise ValueError(f"Camera not found: {camera_name}")

        if camera_id is not None and not 0 <= camera_id < self.model.ncam:
            raise ValueError(f"Invalid camera ID: {camera_id}")

        if mode in ("rgb_array", "depth_array") and camera_id is None:
            camera_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, "side")
            if camera_id == -1:
                raise ValueError("Default camera 'side' not found.")

        if mode in ("rgb_array", "depth_array"):


            if (
                self.renderer is None
                or self.renderer.height != height
                or self.renderer.width != width
                ):
                if self.renderer is not None:
                    self.renderer.close()
                self.renderer = mujoco.Renderer(self.model, height=height, width=width)

            self.renderer.update_scene(self.data, camera=camera_id)
            if mode == "rgb_array":
                return self.renderer.render()

            if mode == "depth_array":
                self.renderer.enable_depth_rendering()
                depth = self.renderer.render()
                self.renderer.disable_depth_rendering()
                return depth
        
        elif mode == "human":
            if self.viewer is None:
                import mujoco.viewer
                self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
                self.viewer_setup()
            self.viewer.sync()

        else:
            raise ValueError(f"Unsupported render mode: {mode}")

    def viewer_setup(self):
        for key, value in DEFAULT_CAMERA_CONFIG.items():
            if isinstance(value, np.ndarray):
                getattr(self.viewer.cam, key)[:] = value
            else:
                setattr(self.viewer.cam, key, value)

    def close(self):
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
