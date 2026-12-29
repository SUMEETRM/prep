import math
import random

random.seed(0)

# Question: What is (2 + 3) * 4?
def propose_steps(steps):
    if not steps:
        return ["2 + 3 = 5", "2 + 3 = 6"]

    if len(steps) == 1:
        if steps[0] == "2 + 3 = 5":
            return ["Answer: 20", "Answer: 10"]
        return ["Answer: 24", "Answer: 12"]

    return []  # Finished


def reward(steps):
    return 1.0 if steps[-1] == "Answer: 20" else 0.0


# Now for actual MCTS
class Node:
    def __init__(self, steps, parent = None):
        self.steps = steps
        self.parent = parent
        self.children = []
        self.untried = propose_steps(steps)
        self.visits = 0
        self.total_reward = 0.0

    def uct(chiold, c = 2):
        q = child.total_reward / child.visits
        bonus = c * math.sqrt(math.log(child.parent.visits)/child.visits)
        return q + bonus
    
    def mcts(simulations = 100):
        root = Node([])
        best_solution = None
        best_reward = -math.inf
        for _ in range(simulations):
            node = root

            # tree traversal: choose child node that maximizes uct
            while not node.untried and node.children:
                node = max(node.children, key = uct)
            
            if node.untried: # understand this better
                # expand, add one untried reasoning step
                action = node.untried.pop(0)
                child = Node(node.steps + [action], parent = node)
                node.children.append(child)
                node = child
            
            # ROLLOUT
            # also need to understand
            steps = node.steps.copy()
            actions = propose_steps(steps)
            while actions:
                steps.append(random.choice(actions))
                actions = propose_steps(steps)
            r = reward(steps)

            if r > best_reward:
                best_reward = r
                best_solution = steps.copy()
            
            #Backup
            while node is not None:
                node.visits += 1
                node.total_reward += r
                node = node.parentWHa
            
        return best_solution
    