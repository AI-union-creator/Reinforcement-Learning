import numpy as np
import random
from random_maze import create_maze

# --- 1. CREATE A RAMDOM MAZE
DIM = 10
maze, start_pos, goal_pos = create_maze(DIM)
print(f"Start Position: {start_pos}")
print(f"Exit Position: {goal_pos}")
print("\nMaze Layout (0=Path, 1=Wall):")
print(maze)
# --- 2. HYPERPARAMETERS ---
alpha = 0.1    # Learning rate
gamma = 1    # Discount factor
epsilon = 0.1  # Exploration rate
episodes = 2000

# Initialize Q-table: (States x Actions) -> (25 x 4)
# Actions: 0: Up, 1: Down, 2: Left, 3: Right
q_table = np.zeros((DIM * DIM, 4))

def get_state(pos):
    return pos[0] * DIM + pos[1] # from position get the state (int)

def get_move(state_idx, action):
    r, c = divmod(state_idx, DIM) # from state get the position (row,column)
    if action == 0: r = max(0, r - 1)    # Up
    elif action == 1: r = min(DIM-1, r + 1) # Down
    elif action == 2: c = max(0, c - 1)    # Left
    elif action == 3: c = min(DIM-1, c + 1) # Right
    return (r, c)

# --- 3. TRAINING LOOP ---
for i in range(episodes):
    total_reward = 0
    curr_pos = start_pos
    done = False
    
    while not done:
        state_idx = get_state(curr_pos)
        
        # Epsilon-greedy action selection
        if random.uniform(0, 1) < epsilon:
            action = random.randint(0, 3)
        else:
            action = np.argmax(q_table[state_idx])
            
        next_pos = get_move(state_idx, action)
        next_state_idx = get_state(next_pos)
        
        # Reward Logic
        if next_pos == goal_pos:
            reward = 100
            done = True
        elif maze[next_pos] == 1: # Hit a wall
            reward = -10
            next_state_idx = state_idx # Stay in place
            done = False
        else:
            reward = -1 # Step penalty
            done = False
        total_reward += reward
        # Update Q-table (Bellman Equation)
        best_next_action = np.argmax(q_table[next_state_idx])
        td_target = reward + gamma * q_table[next_state_idx][best_next_action]
        q_table[state_idx][action] += alpha * (td_target - q_table[state_idx][action])
        
        if not (maze[next_pos] == 1):
            curr_pos = next_pos
    if i % 10 == 0:
        print("Run episode{} with rewards {}".format(i, total_reward), end="\r")


print("Training Complete.")

total_reward = 0
curr_pos = start_pos
done = False
while not done:
    maze[curr_pos] = '2'
    state_idx = get_state(curr_pos)
    action = np.argmax(q_table[state_idx])
    next_pos = get_move(state_idx, action)
    if next_pos == goal_pos:
        reward = 100
        done = True
        maze[next_pos] = '2'
    elif maze[next_pos] == 1: # Hit a wall
        reward = -10
        next_state_idx = state_idx # Stay in place
        done = False
    else:
        reward = -1 # Step penalty
        done = False
    next_state_idx = get_state(next_pos)
    if not (maze[next_pos] == 1):
        curr_pos = next_pos

print(maze)