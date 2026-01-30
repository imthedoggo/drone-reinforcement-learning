import gymnasium as gym
from gymnasium import spaces
import numpy as np


class DroneEnv(gym.Env):
    """
    Gymnasium environment for a drone that must fetch a target and return to base.

    Observation Space:
        - Drone position (x, y)
        - Target position (x, y)
        - Has fetched target (binary)

    Action Space:
        - 0: Stay
        - 1: Up (y+1)
        - 2: Down (y-1)
        - 3: Left (x-1)
        - 4: Right (x+1)

    Reward:
        - Sparse reward: +1 for fetching target, +10 for returning to base with target
    """

    metadata = {'render_modes': ['human']}

    def __init__(self, board_size=20, max_steps=200):
        super().__init__()

        self.board_size = board_size
        self.max_steps = max_steps

        # Action space: 0=stay, 1=up, 2=down, 3=left, 4=right
        self.action_space = spaces.Discrete(5)

        # Observation space: [drone_x, drone_y, target_x, target_y, has_target]
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0]),
            high=np.array([board_size-1, board_size-1, board_size-1, board_size-1, 1]),
            dtype=np.int32
        )

        # Initialize state variables
        self.drone_pos = None
        self.target_pos = None
        self.has_target = False
        self.steps = 0
        self.base_pos = np.array([0, 0])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Drone starts at base (0, 0)
        self.drone_pos = self.base_pos.copy()

        # Generate random target position (not at base)
        while True:
            self.target_pos = np.array([
                self.np_random.integers(0, self.board_size),
                self.np_random.integers(0, self.board_size)
            ])
            if not np.array_equal(self.target_pos, self.base_pos):
                break

        self.has_target = False
        self.steps = 0

        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def step(self, action):
        self.steps += 1

        # Execute action
        if action == 0:  # Stay
            pass
        elif action == 1:  # Up
            self.drone_pos[1] = min(self.drone_pos[1] + 1, self.board_size - 1)
        elif action == 2:  # Down
            self.drone_pos[1] = max(self.drone_pos[1] - 1, 0)
        elif action == 3:  # Left
            self.drone_pos[0] = max(self.drone_pos[0] - 1, 0)
        elif action == 4:  # Right
            self.drone_pos[0] = min(self.drone_pos[0] + 1, self.board_size - 1)

        # Calculate reward (sparse)
        reward = 0
        terminated = False

        # Check if drone reached target
        if not self.has_target and np.array_equal(self.drone_pos, self.target_pos):
            self.has_target = True
            reward = 1

        # Check if drone returned to base with target
        if self.has_target and np.array_equal(self.drone_pos, self.base_pos):
            reward = 10
            terminated = True

        # Check if max steps reached
        truncated = self.steps >= self.max_steps

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, truncated, info

    def _get_obs(self):
        return np.array([
            self.drone_pos[0],
            self.drone_pos[1],
            self.target_pos[0],
            self.target_pos[1],
            int(self.has_target)
        ], dtype=np.int32)

    def _get_info(self):
        return {
            'drone_pos': self.drone_pos.copy(),
            'target_pos': self.target_pos.copy(),
            'has_target': self.has_target,
            'steps': self.steps,
            'distance_to_target': np.linalg.norm(self.drone_pos - self.target_pos),
            'distance_to_base': np.linalg.norm(self.drone_pos - self.base_pos)
        }

    def render(self):
        if self.drone_pos is None:
            return

        # Create board visualization
        board = np.full((self.board_size, self.board_size), '.', dtype=str)

        # Mark base
        board[self.base_pos[1], self.base_pos[0]] = 'B'

        # Mark target (if not fetched)
        if not self.has_target:
            board[self.target_pos[1], self.target_pos[0]] = 'T'

        # Mark drone
        drone_marker = 'D*' if self.has_target else 'D'
        board[self.drone_pos[1], self.drone_pos[0]] = drone_marker[0]

        # Print board (flip y-axis for correct visualization)
        print(f"\nStep: {self.steps}/{self.max_steps}")
        print(f"Has target: {self.has_target}")
        for row in reversed(board):
            print(' '.join(row))
        print()


if __name__ == "__main__":
    # Test the environment
    env = DroneEnv()

    observation, info = env.reset()
    print("Initial observation:", observation)
    print("Initial info:", info)
    env.render()

    # Run a few random steps
    for _ in range(10):
        action = env.action_space.sample()
        observation, reward, terminated, truncated, info = env.step(action)

        print(f"Action: {action}, Reward: {reward}")
        env.render()

        if terminated or truncated:
            print("Episode finished!")
            break