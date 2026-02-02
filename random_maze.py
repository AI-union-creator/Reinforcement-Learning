import numpy as np
import random

def create_maze(dim):
    # 1. Initialize the grid with walls (1)
    maze = np.ones((dim, dim), dtype=int)
    
    # 2. Pick a random starting point and make it a path (0)
    start_x, start_y = random.randint(0, dim-1), random.randint(0, dim-1)
    maze[start_x, start_y] = 0
    
    cells = [(start_x, start_y)]
    
    # 3. Randomized growth (Simplified Prim's)
    while cells:
        x, y = random.choice(cells)
        cells.remove((x, y))
        
        # Check neighbors
        neighbors = [(x-2, y), (x+2, y), (x, y-2), (x, y+2)]
        random.shuffle(neighbors)
        
        for nx, ny in neighbors:
            if 0 <= nx < dim and 0 <= ny < dim and maze[nx, ny] == 1:
                maze[nx, ny] = 0
                maze[(x + nx) // 2, (y + ny) // 2] = 0
                cells.append((nx, ny))

    # 4. Place Start (S) and Exit (E)
    # Find all empty path coordinates
    paths = np.argwhere(maze == 0)
    start_pos = tuple(paths[np.random.randint(len(paths))])
    
    # Ensure exit is not the same as start
    exit_pos = tuple(paths[np.random.randint(len(paths))])
    while exit_pos == start_pos:
        exit_pos = tuple(paths[np.random.randint(len(paths))])
        
    return maze, start_pos, exit_pos
