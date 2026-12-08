class PPOMemory:
    def __init__(self):
        self.actions: list = []
        self.states: list = []
        self.logprobs: list = []
        self.rewards: list[float] = []
        self.state_values: list = []
        self.dones: list[bool] = []
        self.truncateds: list[bool] = []
        self.bootstrap_values: list[float] = []

    def __len__(self) -> int:
        return len(self.rewards)

    def clear(self) -> None:
        self.actions.clear()
        self.states.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.state_values.clear()
        self.dones.clear()
        self.truncateds.clear()
        self.bootstrap_values.clear()

    def snapshot_and_clear(self) -> dict:
        """Copy rollout lists into a dictionary and clear the buffer in place."""
        snapshot = {
            "actions": list(self.actions),
            "states": list(self.states),
            "logprobs": list(self.logprobs),
            "rewards": list(self.rewards),
            "state_values": list(self.state_values),
            "dones": list(self.dones),
            "truncateds": list(self.truncateds),
            "bootstrap_values": list(self.bootstrap_values),
        }
        self.clear()
        return snapshot
