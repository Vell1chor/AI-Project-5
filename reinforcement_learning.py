import numpy as np
import random


def greedy_action(q, state, actions):
    best = max(q.get((state, a), 0.0) for a in actions)
    for a in actions:
        if q.get((state, a), 0.0) == best:
            return a
    


def epsilon_greedy(q, state, actions, epsilon, rng):
    if rng.random() < epsilon:
        return rng.choice(actions)
    return greedy_action(q, state, actions)



def q_learning_update(q, state, action, reward, next_state, actions, alpha, gamma, done):
    if done:
        target = reward
    else:
        target = reward + gamma * float(max((q.get((next_state, a), 0.0) for a in actions)))
   
    old = q.get((state, action), 0.0)
    q[(state, action)] = old + alpha * (target - old)
    

def train_q_learning(env, episodes, alpha, gamma, epsilon, rng):
    q = { }
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = epsilon_greedy(q, state, env.actions, epsilon, rng)
            next_state, reward, done = env.step(action)
            q_learning_update(q, state, action, reward, next_state, env.actions, alpha, gamma, done)
            state = next_state

    return q


def learning_rate(count):
    return 1 / count


def exploration_value(value, count, r_plus, n_e):
    if count < n_e:
        return r_plus
    return value


def optimistic_action(q, counts, state, actions, r_plus, n_e):
    values = [exploration_value(q.get((state, a), 0.0), counts.get((state, a), 0), r_plus, n_e) for a in actions]
    best = max(values)
    for a, v in zip(actions, values):
        if v == best:
            return a

    
def train_optimistic(env, episodes, gamma, r_plus, n_e):
    q = { }
    counts = { }
    for _ in range(episodes):
        state = env.reset()
        done = False
        while not done:
            action = optimistic_action(q, counts, state, env.actions, r_plus, n_e)
            next_state, reward, done = env.step(action)
            counts[(state, action)] = counts.get((state, action), 0) + 1
            q_learning_update(q, state, action, reward, next_state, env.actions,
                              learning_rate(counts[(state, action)]), gamma, done)
            state = next_state
    return q, counts


def to_array(q, env):
    table = np.zeros((env.n_states, len(env.actions)))
    col = {a: i for i, a in enumerate(env.actions)}
    for (state, action), value in q.items():
        table[env.state_index(state), col[action]] = value
    return table


def state_values(table):
    return np.max(table, axis = 1)


def greedy_policy(table):
    return np.argmax(table, axis = 1)