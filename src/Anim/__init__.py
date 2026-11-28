"""
Animation utilities for visualizing AI algorithm progress.

This module provides classes for creating animations that show how
algorithms evolve over time, particularly useful for understanding
the dynamics of topic modeling algorithms like HDP-LDA.
"""

from .hdp_animation import HDPAnimation

__all__ = ['HDPAnimation', 'HDP_LDA']