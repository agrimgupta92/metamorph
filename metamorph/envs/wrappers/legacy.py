import gym


class LegacyObservationWrapper(gym.Wrapper):
    """Observation wrapper using the old Gym API."""

    def observation(self, observation):
        raise NotImplementedError

    def reset(self, **kwargs):
        observation = self.env.reset(**kwargs)
        return self.observation(observation)

    def step(self, action):
        observation, reward, done, info = self.env.step(action)
        return self.observation(observation), reward, done, info