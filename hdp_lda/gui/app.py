"""Tkinter front-end: load a document file, set alpha / gamma / eta, and watch the topics evolve."""

import math
import threading
import tkinter as tk
from tkinter import Button, Frame, Label, Listbox, Scale, Scrollbar, Text, Toplevel, filedialog, messagebox

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from ..model import HDP_LDA
from ..text import load_documents, load_stopwords, tokenize
from .animation import HDPAnimation


class HDPGui:
    def __init__(self, master):
        self.master = master
        master.title("HDP-LDA Runner")

        self.stop_words = set()
        try:
            self.stop_words = load_stopwords()
        except Exception as e:
            messagebox.showerror("NLTK error", f"Could not load the NLTK stop words: {e}\n"
                                               "Documents will be processed without stop-word removal.")


        # --- File Loading ---
        self.file_frame = Frame(master, padx=10, pady=10)
        self.file_frame.pack(fill=tk.X)

        self.load_button = Button(self.file_frame, text="Load Documents (.txt)", command=self.load_file)
        self.load_button.pack(side=tk.LEFT)

        self.filepath_label = Label(self.file_frame, text="No file selected")
        self.filepath_label.pack(side=tk.LEFT, padx=10)

        # --- Parameters ---
        self.params_frame = Frame(master, padx=10, pady=10)
        self.params_frame.pack(fill=tk.X)

        # Alpha parameter (linear scale, reasonable range)
        Label(self.params_frame, text="Alpha:").grid(row=0, column=0, sticky=tk.W)
        self.alpha_slider = Scale(self.params_frame, from_=0.1, to=10.0, resolution=0.1, orient=tk.HORIZONTAL, length=200)
        self.alpha_slider.set(1.0) # Default value
        self.alpha_slider.grid(row=0, column=1)
        self.alpha_value_label = Label(self.params_frame, text="1.0")
        self.alpha_value_label.grid(row=0, column=2, sticky=tk.W, padx=5)
        self.alpha_slider.config(command=lambda val: self.alpha_value_label.config(text=f"{float(val):.3f}"))

        # Gamma parameter (log scale)
        Label(self.params_frame, text="Gamma (log scale):").grid(row=1, column=0, sticky=tk.W)
        # Log scale: 10^-5 to 10^4, so log10 range is -5 to 4
        self.gamma_slider = Scale(self.params_frame, from_=-5, to=4, resolution=0.1, orient=tk.HORIZONTAL, length=200)
        self.gamma_slider.set(math.log10(0.1))  # Default to 0.1, which is log10(0.1) ≈ -1
        self.gamma_slider.grid(row=1, column=1)
        self.gamma_value_label = Label(self.params_frame, text="0.100")
        self.gamma_value_label.grid(row=1, column=2, sticky=tk.W, padx=5)
        self.gamma_slider.config(command=self.update_gamma_label)

        # Eta parameter (log scale)  
        Label(self.params_frame, text="Eta (log scale):").grid(row=2, column=0, sticky=tk.W)
        # Log scale: 10^-5 to 10^2, so log10 range is -5 to 2
        self.eta_slider = Scale(self.params_frame, from_=-5, to=2, resolution=0.1, orient=tk.HORIZONTAL, length=200)
        self.eta_slider.set(math.log10(0.1))  # Default to 0.1, which is log10(0.1) ≈ -1
        self.eta_slider.grid(row=2, column=1)
        self.eta_value_label = Label(self.params_frame, text="0.100")
        self.eta_value_label.grid(row=2, column=2, sticky=tk.W, padx=5)
        self.eta_slider.config(command=self.update_eta_label)

        # Max Iterations (linear scale)
        Label(self.params_frame, text="Max Iterations:").grid(row=3, column=0, sticky=tk.W)
        self.max_iter_slider = Scale(self.params_frame, from_=10, to=1000, resolution=10, orient=tk.HORIZONTAL, length=200)
        self.max_iter_slider.set(100) # Default value
        self.max_iter_slider.grid(row=3, column=1)
        self.max_iter_value_label = Label(self.params_frame, text="100")
        self.max_iter_value_label.grid(row=3, column=2, sticky=tk.W, padx=5)
        self.max_iter_slider.config(command=lambda val: self.max_iter_value_label.config(text=f"{int(float(val))}"))

        # --- Run Button ---
        self.run_button_frame = Frame(master, padx=10, pady=10)
        self.run_button_frame.pack(fill=tk.X)
        self.run_button = Button(self.run_button_frame, text="Run HDP-LDA", command=self.run_algorithm_threaded)
        self.run_button.pack()
        
        self.show_topics_button = Button(self.run_button_frame, text="Show Topic Details", command=self.show_topic_details_window, state=tk.DISABLED)
        self.show_topics_button.pack(side=tk.LEFT, padx=5)

        # --- Plot Area ---
        self.plot_area_frame = Frame(master, padx=10, pady=10, relief=tk.SUNKEN, borderwidth=2)
        self.plot_area_frame.pack(fill=tk.BOTH, expand=True)
        
        # Placeholder label for plot area
        self.status_label_plot_area = Label(self.plot_area_frame, text="Algorithm results and animations will appear here.")
        self.status_label_plot_area.pack(padx=10, pady=10)

        self.documents_path = None
        self.model_instance = None # To store the HDP_LDA model instance
        self.animator = None # To store HDPAnimation instance

        # Animation plot setup (will be populated by setup_animation_canvases)
        self.topic_canvas = None
        self.doc_canvas = None
        self.topic_ax = None
        self.doc_ax = None
        self.topic_anim_frame = None
        self.doc_anim_frame = None
        
        # For topic details window
        self.topic_listbox = None
        self.topic_words_text = None
        
    def update_gamma_label(self, val):
        """Update gamma label with the actual logarithmic value"""
        log_val = float(val)
        actual_val = 10 ** log_val
        self.gamma_value_label.config(text=f"{actual_val:.6f}")
        
    def update_eta_label(self, val):
        """Update eta label with the actual logarithmic value"""
        log_val = float(val)
        actual_val = 10 ** log_val
        self.eta_value_label.config(text=f"{actual_val:.6f}")
        
    def _error(self, title, message):
        """Show an error dialog from any thread (Tk must only be used from the main thread)."""
        self.master.after(0, lambda: messagebox.showerror(title, message))

    def load_file(self):
        filepath = filedialog.askopenfilename(
            title="Select Document File",
            filetypes=(("Text files", "*.txt"), ("All files", "*.*"))
        )
        if filepath:
            self.documents_path = filepath
            self.filepath_label.config(text=filepath.split('/')[-1]) # Show only filename
            print(f"Selected file: {self.documents_path}")
        else:
            self.documents_path = None
            self.filepath_label.config(text="No file selected")
            
    def setup_animation_canvases(self):
        # Clear previous content in plot_area_frame
        for widget in self.plot_area_frame.winfo_children():
            widget.destroy()

        # Main frame to hold both animation plots side-by-side
        animation_main_frame = Frame(self.plot_area_frame)
        animation_main_frame.pack(fill=tk.BOTH, expand=True)

        # Frame for topic evolution (left)
        self.topic_anim_frame = Frame(animation_main_frame, relief=tk.GROOVE, borderwidth=1)
        self.topic_anim_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        topic_fig = Figure(figsize=(6, 5), dpi=100) # Adjusted size
        self.topic_ax = topic_fig.add_subplot(111)
        self.topic_canvas = FigureCanvasTkAgg(topic_fig, master=self.topic_anim_frame)
        self.topic_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.topic_canvas.draw()


        # Frame for document-topic distribution (right)
        self.doc_anim_frame = Frame(animation_main_frame, relief=tk.GROOVE, borderwidth=1)
        self.doc_anim_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5, pady=5)
        doc_fig = Figure(figsize=(6, 5), dpi=100) # Adjusted size
        self.doc_ax = doc_fig.add_subplot(111)
        self.doc_canvas = FigureCanvasTkAgg(doc_fig, master=self.doc_anim_frame)
        self.doc_canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.doc_canvas.draw()
        
        # Initialize animator (it will use these axes)
        # Pass None for history, as it's for live updates
        self.animator = HDPAnimation(index_to_word=self.model_instance.index_to_word if self.model_instance else {})
        # Call setup methods if HDPAnimation has them for real-time
        self.animator.setup_realtime_topic_plot(self.topic_ax)
        if hasattr(self.model_instance, 'D') and self.model_instance.D is not None:
             self.animator.setup_realtime_doc_plot(self.doc_ax, num_docs=self.model_instance.D)

    def realtime_update_callback(self, iteration, current_twc, current_doc_topic_counts, num_docs, total_iterations):
        # This is called from the HDP_LDA thread.
        # Schedule the GUI update to run in the main Tkinter thread.
        self.master.after(0, self._update_gui_animations, iteration, current_twc, current_doc_topic_counts, num_docs, total_iterations)

    def _update_gui_animations(self, iteration, current_twc, current_doc_topic_counts, num_docs, total_iterations):
        # This method runs in the main Tkinter thread.
        if self.animator and self.topic_canvas and self.doc_canvas:
            # Update topic evolution plot
            self.animator.draw_live_topic_frame(self.topic_ax, current_twc, iteration, total_iterations)
            self.topic_canvas.draw_idle()

            # Update document-topic distribution plot
            self.animator.draw_live_doc_frame(self.doc_ax, current_doc_topic_counts, num_docs, iteration, total_iterations)
            self.doc_canvas.draw_idle()

        if iteration == total_iterations -1: # Last iteration
            self.display_results_summary(self.model_instance, in_animation_frame=True)

    def run_algorithm_threaded(self):
        # Wrapper to run the algorithm in a new thread
        if not self.documents_path:
            messagebox.showerror("Error", "Please load a document file first.")
            return

        self.run_button.config(state=tk.DISABLED)
        self.show_topics_button.config(state=tk.DISABLED) # Disable while running
        # Clear plot area and setup animation canvases
        # self.setup_animation_canvases() # Will be called after model init

        # Start the algorithm in a new thread
        thread = threading.Thread(target=self.run_algorithm_logic)
        thread.daemon = True  # Allow main program to exit even if thread is running
        thread.start()
        
    def run_algorithm_logic(self):
        """Runs in a worker thread; every Tk call goes through self.master.after()."""
        try:
            alpha = self.alpha_slider.get()
            gamma = 10 ** self.gamma_slider.get()  # sliders for gamma and eta are in log10 scale
            eta = 10 ** self.eta_slider.get()
            max_iterations = int(self.max_iter_slider.get())

            try:
                raw_documents = load_documents(self.documents_path)
            except OSError as e:
                self._error("File error", f"Could not read {self.documents_path}: {e}")
                return
            if not raw_documents:
                self._error("Error", f"No '### DOCUMENT <n>' sections found in {self.documents_path}.")
                return

            tokenized_docs = [doc for doc in (tokenize(text, self.stop_words) for text in raw_documents) if doc]
            if not tokenized_docs:
                self._error("Error", "Pre-processing left no words.")
                return

            self.model_instance = HDP_LDA(alpha=alpha, gamma=gamma, eta=eta, max_iter=max_iterations)
            indexed_documents = self.model_instance.initialize_vocabulary(tokenized_docs)

            # Setup animation canvases now that model_instance is initialized
            self.master.after(0, self.setup_animation_canvases)

            print(f"Running HDP-LDA on {len(indexed_documents)} documents "
                  f"(alpha={alpha:.3f}, gamma={gamma:.6f}, eta={eta:.6f})")
            self.model_instance.run(indexed_documents, update_callback=self.realtime_update_callback)

        except Exception as e:
            self._error("Algorithm error", f"An error occurred: {e}")
        finally:
            has_topics = self.model_instance is not None and len(self.model_instance.active_topics()) > 0
            self.master.after(0, self.run_button.config, {'state': tk.NORMAL})
            self.master.after(0, self.show_topics_button.config, {'state': tk.NORMAL if has_topics else tk.DISABLED})

    def display_results_summary(self, model, in_animation_frame=False):
        """Print (and, outside the animation view, show) the topics found."""
        if model is None:
            return
        topics = model.active_topics()
        lines = [f"Finished: {len(topics)} topics.", "Top words of the 5 largest topics:"]
        for topic in sorted(topics, key=lambda k: -model.topic_word_sums[k])[:5]:
            lines.append(f"  Topic {topic}: {', '.join(model.top_words(topic, 5))}")
        summary_text = "\n".join(lines)
        print(summary_text)
        if not in_animation_frame:
            for widget in self.plot_area_frame.winfo_children():
                widget.destroy()
            Label(self.plot_area_frame, text=summary_text, justify=tk.LEFT, anchor=tk.NW).pack(
                padx=10, pady=10, fill=tk.BOTH, expand=True)

    def show_topic_details_window(self):
        if not self.model_instance or not self.model_instance.active_topics():
            messagebox.showinfo("No Topics", "Run the HDP-LDA algorithm first, or no topics were discovered.")
            return

        topic_window = Toplevel(self.master)
        topic_window.title("Topic Details")
        topic_window.geometry("600x400") # Adjust size as needed

        main_topic_frame = Frame(topic_window)
        main_topic_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        list_frame = Frame(main_topic_frame)
        list_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        Label(list_frame, text="Topics:").pack(anchor=tk.NW)
        
        scrollbar = Scrollbar(list_frame, orient=tk.VERTICAL)
        # Use tk.Listbox and tk.Text explicitly
        self.topic_listbox = Listbox(list_frame, yscrollcommand=scrollbar.set, exportselection=False)
        
        scrollbar.config(command=self.topic_listbox.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.topic_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        words_frame = Frame(main_topic_frame)
        words_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        Label(words_frame, text="Top Words (Topic - Word: Probability):").pack(anchor=tk.NW)
        self.topic_words_text = Text(words_frame, wrap=tk.WORD, height=10, width=40, relief=tk.SUNKEN, borderwidth=1)
        self.topic_words_text.pack(fill=tk.BOTH, expand=True)
        self.topic_words_text.config(state=tk.DISABLED)

        self.listed_topics = self.model_instance.active_topics()
        for topic in self.listed_topics:
            self.topic_listbox.insert(tk.END, f"Topic {topic}")

        self.topic_listbox.bind("<<ListboxSelect>>", self.on_topic_select_display)

    def on_topic_select_display(self, event):
        if not event.widget.curselection():
            return
            
        selected_index_tuple = event.widget.curselection()
        if not selected_index_tuple:
            return 
        
        topic_idx = self.listed_topics[selected_index_tuple[0]]

        self.topic_words_text.config(state=tk.NORMAL)
        self.topic_words_text.delete(1.0, tk.END)

        try:
            topic_distributions = self.model_instance.get_topic_distributions()
            if topic_idx < len(topic_distributions):
                topic_dist = topic_distributions[topic_idx]
                top_n_words = 20 # Number of top words to display
                
                # Ensure there are words in the vocabulary for this topic
                if len(topic_dist) > 0:
                    top_word_indices = topic_dist.argsort()[-top_n_words:][::-1]
                    
                    words_probs = []
                    for word_idx in top_word_indices:
                        word = self.model_instance.index_to_word.get(word_idx, "N/A")
                        prob = topic_dist[word_idx]
                        words_probs.append(f"{word}: {prob:.4f}")
                    
                    self.topic_words_text.insert(tk.END, "\n".join(words_probs))
                else:
                    self.topic_words_text.insert(tk.END, f"Topic {topic_idx} has no word distribution.")
            else:
                self.topic_words_text.insert(tk.END, f"Details for Topic {topic_idx} not available (index out of bounds).")
        except Exception as e:
            self.topic_words_text.insert(tk.END, f"Error retrieving words for Topic {topic_idx}: {e}")
        
        self.topic_words_text.config(state=tk.DISABLED)
