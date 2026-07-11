"""
Realistic Maze Rendering with Animated Pathfinding and Agent Movement
Using Q-Learning Reinforcement Learning Algorithm

This project demonstrates:
1. Procedural maze generation (DFS algorithm)
2. Q-Learning agent training
3. Real-time animated rendering with Pygame
4. Pathfinding visualization
5. Agent movement with reward mechanics
"""

import numpy as np
import pygame
import random
import time
from collections import deque
from typing import Tuple, List, Dict
import sys

# ============================================================================
# CONFIGURATION
# ============================================================================

class Config:
    """Configuration parameters"""
    # Maze
    MAZE_WIDTH = 21  # Must be odd
    MAZE_HEIGHT = 21  # Must be odd
    CELL_SIZE = 30
    
    # Pygame window
    WINDOW_WIDTH = MAZE_WIDTH * CELL_SIZE
    WINDOW_HEIGHT = MAZE_HEIGHT * CELL_SIZE + 100
    
    # Colors
    COLOR_WALL = (40, 40, 40)
    COLOR_PATH = (220, 220, 220)
    COLOR_AGENT = (0, 150, 255)
    COLOR_GOAL = (0, 255, 100)
    COLOR_VISITED = (200, 200, 220)
    COLOR_OPTIMAL_PATH = (255, 200, 0)
    COLOR_GRID = (100, 100, 100)
    
    # RL Parameters
    LEARNING_RATE = 0.1
    DISCOUNT_FACTOR = 0.99
    EPSILON = 1.0  # Exploration rate
    EPSILON_DECAY = 0.995
    EPSILON_MIN = 0.01
    MAX_EPISODES = 100
    STEPS_LIMIT = 500
    
    # Rewards
    GOAL_REWARD = 100
    STEP_PENALTY = -1
    WALL_PENALTY = -50
    IDLE_PENALTY = -0.1
    
    # Animation
    ANIMATION_SPEED = 50  # FPS
    STEP_DELAY = 0.05  # Seconds between steps during visualization


# ============================================================================
# MAZE GENERATION (Depth-First Search)
# ============================================================================

class MazeGenerator:
    """Generate maze using DFS algorithm"""
    
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.maze = None
        self.generate()
    
    def generate(self):
        """Generate maze using DFS"""
        # Initialize maze with all walls
        self.maze = np.ones((self.height, self.width), dtype=int)
        
        # Start from (1, 1)
        start_x, start_y = 1, 1
        self.maze[start_y, start_x] = 0
        
        stack = [(start_x, start_y)]
        
        while stack:
            current_x, current_y = stack[-1]
            neighbors = []
            
            # Check all 4 directions (2 steps away)
            for dx, dy in [(0, -2), (2, 0), (0, 2), (-2, 0)]:
                nx, ny = current_x + dx, current_y + dy
                
                if 0 < nx < self.width and 0 < ny < self.height and self.maze[ny, nx] == 1:
                    neighbors.append((nx, ny, dx, dy))
            
            if neighbors:
                # Choose random neighbor
                nx, ny, dx, dy = random.choice(neighbors)
                
                # Carve path
                self.maze[ny, nx] = 0
                self.maze[current_y + dy // 2, current_x + dx // 2] = 0
                
                stack.append((nx, ny))
            else:
                stack.pop()
    
    def get_maze(self) -> np.ndarray:
        """Return generated maze"""
        return self.maze.copy()


# ============================================================================
# REINFORCEMENT LEARNING AGENT
# ============================================================================

class QLearningAgent:
    """Q-Learning agent for maze navigation"""
    
    def __init__(self, maze: np.ndarray, config: Config):
        self.maze = maze
        self.config = config
        self.height, self.width = maze.shape
        
        # Find valid positions (paths in maze)
        self.valid_positions = np.where(maze == 0)
        self.valid_positions = list(zip(self.valid_positions[1], self.valid_positions[0]))
        
        # Q-table: state = (x, y), action = direction
        # Actions: 0=up, 1=down, 2=left, 3=right
        self.q_table = {}
        self.actions = [(0, -1), (0, 1), (-1, 0), (1, 0)]  # up, down, left, right
        
        self.epsilon = config.EPSILON
        self.episode = 0
        self.stats = {'rewards': [], 'steps': [], 'epsilon': []}
    
    def _get_state(self, x: int, y: int) -> Tuple[int, int]:
        """Convert position to state"""
        return (x, y)
    
    def _initialize_q_state(self, state: Tuple[int, int]):
        """Initialize Q-values for a state"""
        if state not in self.q_table:
            self.q_table[state] = np.zeros(len(self.actions))
    
    def _is_valid_move(self, x: int, y: int) -> bool:
        """Check if position is valid (within bounds and not wall)"""
        return (0 <= x < self.width and 
                0 <= y < self.height and 
                self.maze[y, x] == 0)
    
    def select_action(self, state: Tuple[int, int], training: bool = True) -> int:
        """Epsilon-greedy action selection"""
        self._initialize_q_state(state)
        
        if training and random.random() < self.epsilon:
            return random.randint(0, len(self.actions) - 1)
        else:
            return np.argmax(self.q_table[state])
    
    def take_action(self, x: int, y: int, action: int) -> Tuple[int, int, float, bool]:
        """
        Execute action and return (new_x, new_y, reward, done)
        """
        dx, dy = self.actions[action]
        new_x, new_y = x + dx, y + dy
        
        # Check collision with wall
        if not self._is_valid_move(new_x, new_y):
            return x, y, self.config.WALL_PENALTY, False
        
        reward = self.config.STEP_PENALTY
        done = False
        
        return new_x, new_y, reward, done
    
    def update_q_value(self, state: Tuple[int, int], action: int, 
                       reward: float, next_state: Tuple[int, int], done: bool):
        """Update Q-value using Q-Learning formula"""
        self._initialize_q_state(state)
        self._initialize_q_state(next_state)
        
        current_q = self.q_table[state][action]
        max_next_q = np.max(self.q_table[next_state]) if not done else 0
        
        new_q = current_q + self.config.LEARNING_RATE * (
            reward + self.config.DISCOUNT_FACTOR * max_next_q - current_q
        )
        
        self.q_table[state][action] = new_q
    
    def train_episode(self, start_pos: Tuple[int, int], 
                     goal_pos: Tuple[int, int]) -> Tuple[float, int, List]:
        """
        Train for one episode
        Returns: (total_reward, steps, trajectory)
        """
        x, y = start_pos
        goal_x, goal_y = goal_pos
        total_reward = 0
        steps = 0
        trajectory = [(x, y)]
        
        while steps < self.config.STEPS_LIMIT:
            state = self._get_state(x, y)
            
            # Check if goal reached
            if x == goal_x and y == goal_y:
                total_reward += self.config.GOAL_REWARD
                
                break
            
            # Select and take action
            action = self.select_action(state, training=True)
            new_x, new_y, reward, done = self.take_action(x, y, action)
            
            # Check if goal reached after movement
            if new_x == goal_x and new_y == goal_y:
                reward = self.config.GOAL_REWARD
                done = True
            
            # Update Q-value
            next_state = self._get_state(new_x, new_y)
            self.update_q_value(state, action, reward, next_state, done)
            
            # Update state
            x, y = new_x, new_y
            total_reward += reward
            steps += 1
            trajectory.append((x, y))
            
            if done:
                break
        
        # Update episode stats
        self.episode += 1
        self.stats['rewards'].append(total_reward)
        self.stats['steps'].append(steps)
        self.stats['epsilon'].append(self.epsilon)
        
        # Decay epsilon
        self.epsilon = max(self.config.EPSILON_MIN, 
                          self.epsilon * self.config.EPSILON_DECAY)
        
        return total_reward, steps, trajectory
    
    def get_optimal_path(self, start_pos: Tuple[int, int], 
                        goal_pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        Get optimal path using trained Q-values (greedy policy)
        """
        x, y = start_pos
        goal_x, goal_y = goal_pos
        path = [(x, y)]
        visited = set([(x, y)])
        max_steps = 500
        
        for _ in range(max_steps):
            if x == goal_x and y == goal_y:
                break
            
            state = self._get_state(x, y)
            self._initialize_q_state(state)
            
            # Choose best action
            action = np.argmax(self.q_table[state])
            dx, dy = self.actions[action]
            new_x, new_y = x + dx, y + dy
            
            # Validate move
            if not self._is_valid_move(new_x, new_y):
                # Try other actions if best action is invalid
                valid_actions = []
                for i, (dx, dy) in enumerate(self.actions):
                    test_x, test_y = x + dx, y + dy
                    if self._is_valid_move(test_x, test_y):
                        valid_actions.append(i)
                
                if not valid_actions:
                    break
                action = random.choice(valid_actions)
                new_x, new_y = x + self.actions[action][0], y + self.actions[action][1]
            
            # Avoid infinite loops
            if (new_x, new_y) in visited:
                break
            
            x, y = new_x, new_y
            path.append((x, y))
            visited.add((x, y))
        
        return path


# ============================================================================
# PYGAME VISUALIZATION
# ============================================================================

class MazeVisualizer:
    """Handle maze visualization and animation"""
    
    def __init__(self, maze: np.ndarray, config: Config):
        self.maze = maze
        self.config = config
        self.height, self.width = maze.shape
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((config.WINDOW_WIDTH, config.WINDOW_HEIGHT))
        pygame.display.set_caption("RL Maze: Animated Pathfinding & Agent Movement")
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.Font(None, 24)
        self.font_large = pygame.font.Font(None, 32)
    
    def draw_maze(self):
        """Draw maze structure"""
        for y in range(self.height):
            for x in range(self.width):
                rect = pygame.Rect(x * self.config.CELL_SIZE, 
                                  y * self.config.CELL_SIZE,
                                  self.config.CELL_SIZE, 
                                  self.config.CELL_SIZE)
                
                if self.maze[y, x] == 1:  # Wall
                    pygame.draw.rect(self.screen, self.config.COLOR_WALL, rect)
                else:  # Path
                    pygame.draw.rect(self.screen, self.config.COLOR_PATH, rect)
                
                # Grid lines
                pygame.draw.rect(self.screen, self.config.COLOR_GRID, rect, 1)
    
    def draw_visited_path(self, path: List[Tuple[int, int]]):
        """Draw visited path with gradient"""
        for i, (x, y) in enumerate(path):
            # Gradient effect
            intensity = int(200 * (i / max(len(path), 1)))
            color = (100, 150 + intensity // 2, 200)
            
            rect = pygame.Rect(x * self.config.CELL_SIZE + 2,
                              y * self.config.CELL_SIZE + 2,
                              self.config.CELL_SIZE - 4,
                              self.config.CELL_SIZE - 4)
            pygame.draw.rect(self.screen, color, rect)
    
    def draw_optimal_path(self, path: List[Tuple[int, int]]):
        """Draw optimal path after training"""
        for i, (x, y) in enumerate(path):
            if i > 0:  # Skip start point
                rect = pygame.Rect(x * self.config.CELL_SIZE + 5,
                                  y * self.config.CELL_SIZE + 5,
                                  self.config.CELL_SIZE - 10,
                                  self.config.CELL_SIZE - 10)
                pygame.draw.rect(self.screen, self.config.COLOR_OPTIMAL_PATH, rect)
    
    def draw_agent(self, x: int, y: int, color=None):
        """Draw agent circle"""
        if color is None:
            color = self.config.COLOR_AGENT
        
        center_x = x * self.config.CELL_SIZE + self.config.CELL_SIZE // 2
        center_y = y * self.config.CELL_SIZE + self.config.CELL_SIZE // 2
        
        pygame.draw.circle(self.screen, color, (center_x, center_y), 
                          self.config.CELL_SIZE // 3)
    
    def draw_goal(self, x: int, y: int):
        """Draw goal marker"""
        center_x = x * self.config.CELL_SIZE + self.config.CELL_SIZE // 2
        center_y = y * self.config.CELL_SIZE + self.config.CELL_SIZE // 2
        
        pygame.draw.circle(self.screen, self.config.COLOR_GOAL, (center_x, center_y), 
                          self.config.CELL_SIZE // 4)
        pygame.draw.circle(self.screen, (255, 255, 255), (center_x, center_y), 
                          self.config.CELL_SIZE // 4, 2)
    
    def draw_text(self, text: str, x: int, y: int, font=None, color=(0, 0, 0)):
        """Draw text on screen"""
        if font is None:
            font = self.font_small
        surface = font.render(text, True, color)
        self.screen.blit(surface, (x, y))
    
    def draw_hud(self, episode: int, total_episodes: int, reward: float, 
                 steps: int, epsilon: float):
        """Draw heads-up display with stats"""
        hud_y = self.config.WINDOW_HEIGHT - 90
        
        pygame.draw.rect(self.screen, (220, 220, 220), 
                        (0, hud_y, self.config.WINDOW_WIDTH, 90))
        pygame.draw.rect(self.screen, (0, 0, 0), 
                        (0, hud_y, self.config.WINDOW_WIDTH, 90), 2)
        
        texts = [
            f"Episode: {episode}/{total_episodes}",
            f"Reward: {reward:.1f}  |  Steps: {steps}  |  ε: {epsilon:.3f}"
        ]
        
        for i, text in enumerate(texts):
            self.draw_text(text, 10, hud_y + 10 + i * 30, self.font_small)
    
    def animate_agent_movement(self, path: List[Tuple[int, int]], 
                              goal_pos: Tuple[int, int],
                              episode: int, total_episodes: int,
                              reward: float, steps: int, epsilon: float):
        """Animate agent movement along path"""
        for i, (x, y) in enumerate(path):
            # Check for quit event
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
            
            # Clear and redraw
            self.screen.fill((255, 255, 255))
            self.draw_maze()
            self.draw_visited_path(path[:i+1])
            self.draw_goal(goal_pos[0], goal_pos[1])
            self.draw_agent(x, y)
            self.draw_hud(episode, total_episodes, reward, steps, epsilon)
            
            pygame.display.flip()
            self.clock.tick(1 / self.config.STEP_DELAY)
        
        return True
    
    def show_optimal_path(self, optimal_path: List[Tuple[int, int]], 
                         goal_pos: Tuple[int, int]):
        """Show optimal path discovered"""
        show_for_frames = int(3 * 60)  # 3 seconds at 60 FPS
        
        for frame in range(show_for_frames):
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
            
            self.screen.fill((255, 255, 255))
            self.draw_maze()
            self.draw_optimal_path(optimal_path)
            self.draw_goal(goal_pos[0], goal_pos[1])
            self.draw_agent(optimal_path[0][0], optimal_path[0][1])
            
            # Draw title
            title = self.font_large.render("OPTIMAL PATH LEARNED!", True, (0, 150, 0))
            self.screen.blit(title, (20, self.config.WINDOW_HEIGHT - 80))
            
            pygame.display.flip()
            self.clock.tick(60)
        
        return True
    
    def quit(self):
        """Clean up pygame"""
        pygame.quit()


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

class MazeRLSystem:
    """Complete RL system for maze navigation"""
    
    def __init__(self, config: Config = None):
        self.config = config or Config()
        
        # Generate maze
        print("Generating maze...")
        maze_gen = MazeGenerator(self.config.MAZE_WIDTH, self.config.MAZE_HEIGHT)
        self.maze = maze_gen.get_maze()
        
        # Initialize agent
        print("Initializing RL agent...")
        self.agent = QLearningAgent(self.maze, self.config)
        
        # Initialize visualizer
        print("Initializing visualizer...")
        self.visualizer = MazeVisualizer(self.maze, self.config)
        
        # Find start and goal positions
        self.start_pos = self._find_valid_position()
        self.goal_pos = self._find_valid_position(exclude=self.start_pos)
    
    def _find_valid_position(self, exclude=None) -> Tuple[int, int]:
        """Find random valid position in maze"""
        while True:
            x = random.randint(1, self.config.MAZE_WIDTH - 2)
            y = random.randint(1, self.config.MAZE_HEIGHT - 2)
            
            if self.maze[y, x] == 0 and (exclude is None or (x, y) != exclude):
                return (x, y)
    
    def train(self):
        """Train agent for multiple episodes"""
        print(f"\nStarting training for {self.config.MAX_EPISODES} episodes...")
        print(f"Maze size: {self.config.MAZE_WIDTH}x{self.config.MAZE_HEIGHT}")
        print(f"Start: {self.start_pos}, Goal: {self.goal_pos}\n")
        
        try:
            for episode in range(self.config.MAX_EPISODES):
                # Train for one episode
                reward, steps, trajectory = self.agent.train_episode(
                    self.start_pos, self.goal_pos
                )
                
                # Print progress
                if (episode + 1) % 10 == 0:
                    avg_reward = np.mean(self.agent.stats['rewards'][-10:])
                    print(f"Episode {episode + 1}/{self.config.MAX_EPISODES} | "
                          f"Reward: {reward:.1f} | Steps: {steps} | "
                          f"Avg Reward: {avg_reward:.1f} | ε: {self.agent.epsilon:.3f}")
                
                # Animate every 10 episodes
                if (episode + 1) % 10 == 0:
                    if not self.visualizer.animate_agent_movement(
                        trajectory, self.goal_pos, episode + 1,
                        self.config.MAX_EPISODES, reward, steps, 
                        self.agent.epsilon
                    ):
                        break
        
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
        
        finally:
            print("\nTraining completed!")
            self._print_statistics()
            self._show_final_result()
    
    def _print_statistics(self):
        """Print training statistics"""
        print("\n" + "="*60)
        print("TRAINING STATISTICS")
        print("="*60)
        
        rewards = self.agent.stats['rewards']
        steps = self.agent.stats['steps']
        
        print(f"Total episodes: {len(rewards)}")
        print(f"Average reward: {np.mean(rewards):.2f}")
        print(f"Max reward: {np.max(rewards):.2f}")
        print(f"Min reward: {np.min(rewards):.2f}")
        print(f"Average steps: {np.mean(steps):.2f}")
        print(f"Min steps: {np.min(steps)}")
        print(f"Max steps: {np.max(steps)}")
        print(f"Q-table states explored: {len(self.agent.q_table)}")
    
    def _show_final_result(self):
        """Show optimal path after training"""
        print("\nComputing optimal path...")
        optimal_path = self.agent.get_optimal_path(self.start_pos, self.goal_pos)
        
        print(f"Optimal path length: {len(optimal_path)}")
        print("Displaying optimal path for 3 seconds...")
        
        if self.visualizer.show_optimal_path(optimal_path, self.goal_pos):
            print("Visualization complete!")
        
        self.visualizer.quit()
    
    def run(self):
        """Main execution"""
        self.train()


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    """Main entry point"""
    print("\n" + "="*60)
    print("REINFORCEMENT LEARNING MAZE PROJECT")
    print("Realistic Maze Rendering with Animated Pathfinding")
    print("="*60)
    
    # Create configuration
    config = Config()
    
    # Create and run system
    system = MazeRLSystem(config)
    system.run()


if __name__ == "__main__":
    main()
