import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation # Keep for offline/potential future use
from matplotlib.patches import Circle
import math
from functools import partial
from collections import Counter

class HDPAnimation:
    def __init__(self, topic_word_counts_history, max_iter, index_to_word=None,
                 base_radius_scale=0.4, min_display_count=1): # Added params for live
        # For offline animation (saving to GIF)
        self.topic_word_counts_history_offline = topic_word_counts_history
        self.max_iter_offline = max_iter
        
        # For both live and offline
        self.index_to_word = index_to_word if index_to_word else {}

        # Attributes for live animation state
        self.live_all_topic_ids = set()
        self.live_colors = {}
        self.live_positions = {}
        self.live_peak_counts = {}
        self.live_max_topics_ever = 0
        
        self.plot_width = 10 
        self.plot_height = 8
        self.x_spacing = 1.2 # Adjusted spacing
        self.y_spacing = 1.2

        self.base_radius_scale = base_radius_scale
        self.min_display_count = min_display_count
        
        # For doc animation color consistency
        self.doc_topic_colors_map = {}


    def _ensure_topic_visual_properties(self, topic_id, current_num_topics_in_frame):
        """Dynamically assign colors and positions for live animation."""
        self.live_all_topic_ids.add(topic_id)
        
        # Assign color if new
        if topic_id not in self.live_colors:
            # Use a colormap; 'tab20' or 'viridis' are good options
            # Ensure we handle more topics than the colormap typically supports by cycling
            cmap = plt.get_cmap('tab20') # tab20 has 20 distinct colors
            num_assigned_colors = len(self.live_colors)
            self.live_colors[topic_id] = cmap(num_assigned_colors % cmap.N if cmap.N > 0 else 0)

        # Re-calculate positions if the number of active topics changes significantly
        # or if a new topic requires adding to the grid.
        # For simplicity, always recalculate if a new topic ID is added to live_all_topic_ids
        # or if current_num_topics_in_frame > self.live_max_topics_ever (meaning grid might expand)

        # Only recalculate positions if the set of all_topic_ids has grown
        # or if the layout needs to adapt to a new max number of topics.
        # This is a heuristic; more sophisticated layout stability could be added.
        if topic_id not in self.live_positions or current_num_topics_in_frame > self.live_max_topics_ever :
            self.live_max_topics_ever = max(self.live_max_topics_ever, len(self.live_all_topic_ids))
            
            sorted_live_ids = sorted(list(self.live_all_topic_ids))
            num_active_topics_total = len(sorted_live_ids)
            if num_active_topics_total == 0: return

            grid_cols = math.ceil(math.sqrt(num_active_topics_total))
            grid_rows = math.ceil(num_active_topics_total / grid_cols) if grid_cols > 0 else 1
            
            current_plot_width = max(1, grid_cols * self.x_spacing)
            current_plot_height = max(1, grid_rows * self.y_spacing)

            for i, t_id in enumerate(sorted_live_ids):
                row = i // grid_cols
                col = i % grid_cols
                pos_x = (col - (grid_cols - 1) / 2) * self.x_spacing
                pos_y = (row - (grid_rows - 1) / 2) * self.y_spacing 
                self.live_positions[t_id] = (pos_x, pos_y)
            
            # Update plot limits if they changed due to grid resize
            self.plot_width = current_plot_width
            self.plot_height = current_plot_height


    def setup_realtime_topic_plot(self, ax):
        ax.clear()
        ax.set_title("HDP Topic Evolution (Live)")
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        # Reset live state for a new run
        self.live_all_topic_ids = set()
        self.live_colors = {}
        self.live_positions = {}
        self.live_peak_counts = {}
        self.live_max_topics_ever = 0

    def draw_live_topic_frame(self, ax, current_twc_snapshot, iteration, total_iterations):
        ax.clear()
        if not isinstance(current_twc_snapshot, np.ndarray) or current_twc_snapshot.ndim != 2:
            ax.text(0.5, 0.5, "Waiting for data...", ha='center', va='center', transform=ax.transAxes)
            return

        num_topics_this_iter, num_words = current_twc_snapshot.shape
        
        current_iter_global_counts = {}
        active_topic_ids_this_frame = []

        for topic_id in range(num_topics_this_iter):
            count = np.sum(current_twc_snapshot[topic_id, :])
            if count > 0:
                current_iter_global_counts[topic_id] = count
                active_topic_ids_this_frame.append(topic_id)
                self.live_peak_counts[topic_id] = max(self.live_peak_counts.get(topic_id, 0), count)
                self._ensure_topic_visual_properties(topic_id, len(active_topic_ids_this_frame))
        
        # Set plot limits based on calculated grid size, ensure some padding
        padding_x = self.x_spacing 
        padding_y = self.y_spacing
        ax.set_xlim(-self.plot_width / 2 - padding_x, self.plot_width / 2 + padding_x)
        ax.set_ylim(-self.plot_height / 2 - padding_y, self.plot_height / 2 + padding_y)

        if not active_topic_ids_this_frame:
            ax.text(0.5, 0.5, "No active topics this iteration.", ha='center', va='center', transform=ax.transAxes)
        else:
            for topic_id in sorted(active_topic_ids_this_frame): # Draw only currently active topics
                count = current_iter_global_counts.get(topic_id, 0)
                if count < self.min_display_count:
                    continue

                pos = self.live_positions.get(topic_id)
                color = self.live_colors.get(topic_id, 'gray')
                if pos is None: continue

                relative_strength = count / max(1, self.live_peak_counts.get(topic_id, 1))
                radius = np.sqrt(relative_strength) * self.base_radius_scale
                radius = max(0.02 * self.base_radius_scale, radius)

                alpha_val = 0.5 * relative_strength + 0.5
                alpha_val = min(1.0, max(0.2, alpha_val))

                circle = Circle(pos, radius, color=color, alpha=alpha_val, ec='black', lw=0.5)
                ax.add_patch(circle)
                
                # Add topic ID text
                font_size = max(5, int(10 * self.base_radius_scale * np.sqrt(relative_strength)))
                text_color = 'white' if sum(color[:3]) * alpha_val < 1.5 else 'black' # Adjust for alpha
                ax.text(pos[0], pos[1], f"T{topic_id}", ha='center', va='center', fontsize=font_size, color=text_color)


        ax.set_title(f"Topic Evolution - Iteration {iteration + 1}/{total_iterations}")
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([])
        ax.set_yticks([])
        # plt.tight_layout() # Avoid using plt.tight_layout with embedded canvases frequently

    def setup_realtime_doc_plot(self, ax, num_docs):
        ax.clear()
        ax.set_title('Document Topic Proportions (Live)')
        ax.set_ylabel('Topic Proportion')
        ax.set_xlabel('Documents')
        if num_docs > 0:
            ax.set_xticks(range(num_docs))
            ax.set_xticklabels([f'D{i}' for i in range(num_docs)], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        self.doc_topic_colors_map = {} # Reset for new run

    def draw_live_doc_frame(self, ax, current_doc_topic_counters, num_docs, iteration, total_iterations):
        ax.clear()
        if not current_doc_topic_counters or num_docs == 0:
            ax.text(0.5, 0.5, "Waiting for data...", ha='center', va='center', transform=ax.transAxes)
            return

        # Normalize current_doc_topic_counters for this iteration
        doc_dists_for_iter = []
        all_topic_ids_this_frame = set()
        for doc_counter in current_doc_topic_counters: # list of Counters
            total_words_in_doc = sum(doc_counter.values())
            dist = {topic_id: count / total_words_in_doc
                    for topic_id, count in doc_counter.items()} if total_words_in_doc > 0 else {}
            doc_dists_for_iter.append(dist)
            all_topic_ids_this_frame.update(dist.keys())

        if not all_topic_ids_this_frame:
            ax.text(0.5, 0.5, "No topics in documents this iteration.", ha='center', va='center', transform=ax.transAxes)
        else:
            sorted_topic_ids_this_frame = sorted(list(all_topic_ids_this_frame))
            
            # Ensure colors for topics in this frame, trying to be consistent with topic_evolution plot
            cmap_doc = plt.get_cmap('tab20')
            for i, topic_id in enumerate(sorted_topic_ids_this_frame):
                if topic_id not in self.doc_topic_colors_map:
                    if topic_id in self.live_colors: # Prefer color from topic_evolution
                        self.doc_topic_colors_map[topic_id] = self.live_colors[topic_id]
                    else: # Assign a new color if not seen in topic_evolution yet
                        num_assigned_doc_colors = len(self.doc_topic_colors_map)
                        self.doc_topic_colors_map[topic_id] = cmap_doc(num_assigned_doc_colors % cmap_doc.N if cmap_doc.N > 0 else 0)


            bottoms = np.zeros(num_docs)
            for topic_id in sorted_topic_ids_this_frame:
                heights = np.array([doc_dist.get(topic_id, 0) for doc_dist in doc_dists_for_iter])
                color = self.doc_topic_colors_map.get(topic_id, 'gray')
                ax.bar(range(num_docs), heights, bottom=bottoms, color=color, label=f'T{topic_id}' if iteration < 2 else None) # Add legend only for first few frames
                bottoms += heights
        
        ax.set_title(f'Doc Proportions - Iteration {iteration + 1}/{total_iterations}')
        ax.set_ylabel('Topic Proportion')
        ax.set_xlabel('Documents')
        if num_docs > 0:
            ax.set_xticks(range(num_docs))
            ax.set_xticklabels([f'D{i}' for i in range(num_docs)], rotation=30, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        
        # Simple legend for the first few iterations to identify colors
        if iteration < 2 and all_topic_ids_this_frame:
             handles, labels = ax.get_legend_handles_labels()
             if handles: # Only show legend if there are items
                by_label = dict(zip(labels, handles)) # Remove duplicate labels
                ax.legend(by_label.values(), by_label.keys(), title="Topics", fontsize='small', loc='upper right', bbox_to_anchor=(1.25, 1))


    # --- Methods for OFFLINE animation generation (saving to GIF) ---
    # These methods (_prepare_animation_data, _update_frame, animate_topics, etc.)
    # would use self.topic_word_counts_history_offline and self.max_iter_offline
    # Their internal logic can remain largely the same as your original implementation,
    # but ensure they use the '_offline' suffixed attributes for data.
    # For brevity, I'm not re-pasting them here but they should be adapted if kept.
    # Example adaptation for _prepare_animation_data:
    def _prepare_offline_animation_data(self):
        if not self.topic_word_counts_history_offline: # Use offline history
            print("Warning: Topic word counts history (offline) is empty.")
            return False
        
        # Reset attributes used by offline animation preparation
        self.global_topic_counts_over_time = [] # Specific to offline
        self.all_topic_ids_offline = set()      # Specific to offline
        self.colors_offline = {}                # Specific to offline
        self.positions_offline = {}             # Specific to offline
        self.peak_counts_offline = {}           # Specific to offline
        self.max_topics_ever_offline = 0        # Specific to offline

        for i, twc_snapshot in enumerate(self.topic_word_counts_history_offline): # Use offline history
            if not isinstance(twc_snapshot, np.ndarray) or twc_snapshot.ndim != 2:
                self.global_topic_counts_over_time.append({})
                continue
            # ... rest of the logic from your original _prepare_animation_data ...
            # ... ensuring to use self.all_topic_ids_offline, self.colors_offline etc. ...
            # Example:
            # current_iter_global_counts = {}
            # num_topics_this_iter = twc_snapshot.shape[0]
            # self.max_topics_ever_offline = max(self.max_topics_ever_offline, num_topics_this_iter)
            # for topic_id in range(num_topics_this_iter):
            #     count = np.sum(twc_snapshot[topic_id, :])
            #     if count > 0:
            #         current_iter_global_counts[topic_id] = count
            #         self.all_topic_ids_offline.add(topic_id)
            #         self.peak_counts_offline[topic_id] = max(self.peak_counts_offline.get(topic_id, 0), count)
            # self.global_topic_counts_over_time.append(current_iter_global_counts)
        
        # if not self.all_topic_ids_offline: return False
        # cmap = plt.get_cmap('viridis')
        # sorted_topic_ids = sorted(list(self.all_topic_ids_offline))
        # for i, topic_id in enumerate(sorted_topic_ids):
        #    self.colors_offline[topic_id] = cmap(...)
        # ... and so on for positions_offline ...
        return True # Placeholder

    # You would then have animate_topics_offline and animate_document_topics_offline
    # that use these _offline attributes and the original FuncAnimation logic.
    # For now, I'll omit the full reimplementation of offline methods for brevity.
    # Just ensure they are distinct from the live update logic.

    # Keep your original _get_normalized_doc_topic_distributions, _update_doc_topic_frame,
    # and animate_document_topics if you want to retain offline GIF generation for document topics.
    # Adapt them to use offline history data if necessary.
    def _get_normalized_doc_topic_distributions(self, history_doc_topic_counts): # This can be general
        all_distributions = []
        for iteration_doc_counters in history_doc_topic_counts:
            doc_dists_for_iter = []
            for doc_counter in iteration_doc_counters:
                total_words_in_doc = sum(doc_counter.values())
                dist = {topic_id: count / total_words_in_doc
                        for topic_id, count in doc_counter.items()} if total_words_in_doc > 0 else {}
                doc_dists_for_iter.append(dist)
            all_distributions.append(doc_dists_for_iter)
        return all_distributions