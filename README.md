# Snake AI with Deep Q-Learning

An implementation of a Snake AI using Deep Q-Learning (DQN). The AI learns to play Snake through reinforcement learning, getting better over time by learning from its mistakes and successes.

## Quick Start

1. **Setup environment**:

```bash
python -m venv snake_env
source snake_env/bin/activate

pip install -r requirements.txt
```

2. **Train the AI**:

```bash
python agent.py
```

## How It Works

The AI uses Deep Q-Learning to learn optimal strategies:

1. **State Representation**: The AI sees 11 features about the current game state:

   - Danger detection (3 features): obstacles straight ahead, to the right, to the left
   - Current direction (4 features): moving up, down, left, or right
   - Food location (4 features): food is up, down, left, or right relative to snake head

2. **Actions**: The AI can choose from 3 actions:

   - Go straight
   - Turn right
   - Turn left

3. **Learning**: The AI learns by:
   - Getting +10 reward for eating food
   - Getting -10 penalty for dying
   - Using experience replay to learn from past games
   - Balancing exploration (trying new things) vs exploitation (using what it learned)

## File Structure

- `agent.py` - The main AI agent with Deep Q-Learning logic
- `game.py` - Snake game environment for AI training
- `model.py` - Neural network architecture and training logic
- `helper.py` - Visualization tools for training progress
- `requirements.txt` - Python dependencies

## Training Tips

- The AI starts by making random moves (exploration)
- As it plays more games, it relies more on its learned knowledge
- Training progress is shown in real-time graphs
- Best models are automatically saved to `saved_models/`
- You can stop training anytime with Ctrl+C

## Customization

Key parameters capable of being adjusted in `agent.py`:

- `MAX_MEMORY`: How many past experiences to remember
- `BATCH_SIZE`: How many experiences to learn from at once
- `LEARNING_RATE`: How fast the AI learns (smaller = more stable)
- `DISCOUNT_FACTOR`: How much the AI values future rewards
