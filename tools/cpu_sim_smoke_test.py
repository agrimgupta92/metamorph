import argparse
import time

import numpy as np

from metamorph.config import cfg
from metamorph.envs.tasks.task import make_env


parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=50)
parser.add_argument("--render", action="store_true")
parser.add_argument("--random", action="store_true")
args = parser.parse_args()

# Load the configuration used by the previous experiment.
cfg.merge_from_file("output/config.yaml")

# Select just one morphology instead of loading all 100.
walkers = list(cfg.ENV.WALKERS)
if not walkers:
    raise RuntimeError("No UNIMAL morphologies found in configuration.")

agent_name = walkers[0]
cfg.ENV.WALKERS = [agent_name]

print(f"Loading morphology: {agent_name}", flush=True)

# Construct the actual UNIMAL locomotion environment.
env = make_env(agent_name)
base_env = env.unwrapped

try:
    obs = env.reset()

    print("Simulation initialized!", flush=True)
    print("Number of positions:", base_env.model.nq)
    print("Number of velocities:", base_env.model.nv)
    print("Number of actuators:", base_env.model.nu)
    print("Action space:", env.action_space.shape, flush=True)

    for i in range(args.steps):

        if args.random:
            action = env.action_space.sample()
        else:
            action = np.zeros(
                env.action_space.shape, dtype=np.float32
            )

        obs, reward, done, info = env.step(action)

        if args.render:
            base_env.render(mode="human")
            time.sleep(1 / 60)

        if i % 10 == 0:
            print(
                f"Step {i + 1}/{args.steps}, "
                f"simulation time: {base_env.data.time:.3f}s, "
                f"reward: {reward:.3f}",
                flush=True,
            )

        if done:
            print("Episode terminated. Resetting...", flush=True)
            obs = env.reset()

    print("Simulation test completed!", flush=True)

finally:
    env.close()