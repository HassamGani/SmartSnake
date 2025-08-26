"""
Training Progress Visualization

This module provides real-time plotting of training progress for the Snake AI.
Works both in Jupyter notebooks and standalone Python scripts.
"""

import matplotlib.pyplot as plt
from typing import List
import matplotlib
import os

# Configure matplotlib for different environments
if os.name == 'nt':  # Windows
    matplotlib.use('TkAgg')
elif 'DISPLAY' not in os.environ:  # Headless environment
    matplotlib.use('Agg')
else:  # Linux/Mac with display
    try:
        matplotlib.use('TkAgg')
    except:
        # Fallback to default backend
        pass

# Try to import IPython display for notebook compatibility
try:
    from IPython import display
    JUPYTER_AVAILABLE = True
except ImportError:
    JUPYTER_AVAILABLE = False

# Enable interactive plotting
plt.ion()


def plot(scores: List[int], mean_scores: List[float]) -> None:
    """
    Plot training progress showing individual scores and running average
    
    Args:
        scores: List of scores from each game
        mean_scores: List of running average scores
    """
    try:
        # Clear previous output in Jupyter notebooks
        if JUPYTER_AVAILABLE:
            display.clear_output(wait=True)
            display.display(plt.gcf())
        
        # Clear the current figure
        plt.clf()
        
        # Set up the plot
        plt.title('Snake AI Training Progress', fontsize=16)
        plt.xlabel('Game Number', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        
        # Plot the data
        plt.plot(scores, label='Game Scores', color='lightblue', alpha=0.7)
        plt.plot(mean_scores, label='Average Score', color='orange', linewidth=2)
        
        # Set reasonable y-axis limits
        plt.ylim(ymin=0)
        if scores:
            plt.ylim(ymax=max(max(scores), max(mean_scores) if mean_scores else 0) * 1.1)
        
        # Add value annotations for the latest points
        if scores:
            plt.text(len(scores) - 1, scores[-1], f'{scores[-1]}', 
                    ha='center', va='bottom', fontweight='bold')
        if mean_scores:
            plt.text(len(mean_scores) - 1, mean_scores[-1], f'{mean_scores[-1]:.1f}', 
                    ha='center', va='bottom', fontweight='bold')
        
        # Add legend and grid
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Show the plot
        plt.tight_layout()
        if JUPYTER_AVAILABLE:
            plt.show(block=False)
        else:
            plt.show(block=False)
            plt.draw()
        
        plt.pause(0.1)  # Brief pause to allow GUI update
        
    except Exception as e:
        # Fallback: just print progress if plotting fails
        if scores:
            latest_score = scores[-1]
            avg_score = mean_scores[-1] if mean_scores else 0
            print(f"Game {len(scores):4d} | Score: {latest_score:2d} | Average: {avg_score:.1f}")


def save_plot(scores: List[int], mean_scores: List[float], filename: str = 'training_progress.png') -> None:
    """Save the current training plot to a file"""
    try:
        plot(scores, mean_scores)
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Training plot saved as {filename}")
    except Exception as e:
        print(f"Could not save plot: {e}")