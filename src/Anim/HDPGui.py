import tkinter as tk
from tkinter import filedialog, Scale, Button, Label, Frame, messagebox, Listbox, Scrollbar, Text, Toplevel # Added Listbox, Scrollbar, Text, Toplevel
import re
import os
import sys
import nltk
import threading
import math

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Add project root to sys.path to allow importing Anim.hdp_from_scratch and Anim.hdp_animation
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

try:
    from Anim.hdp_from_scratch import HDP_LDA
    from Anim.hdp_animation import HDPAnimation
except ImportError as e:
    print(f"CRITICAL ERROR: Could not import HDP_LDA from hdp_from_scratch.py. Ensure it's in the project root: {project_root}. Error: {e}")
    HDP_LDA = None # Fallback to prevent further errors if import fails

class HDPGui:
    def __init__(self, master):
        self.master = master
        master.title("HDP-LDA Runner")

        # Initialize NLTK resources once
        self.stop_words = set()
        self.tokenizer = None
        try:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(nltk.corpus.stopwords.words('english'))
            self.tokenizer = nltk.WordPunctTokenizer()
        except Exception as e:
            messagebox.showerror("NLTK Initialization Error", f"Failed to load NLTK resources (stopwords, tokenizer): {e}\nPreprocessing might not work correctly.")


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
        self.topic_anim_canvas = None
        self.doc_anim_canvas = None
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
        
    def _load_documents_from_file(self, file_path):
        """Loads documents from a .txt file, expecting '### DOCUMENT X' headers."""
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            # Regex to find documents separated by "### DOCUMENT <number>"
            doc_pattern = r'### DOCUMENT \d+\n(.*?)(?=### DOCUMENT \d+|\Z)'
            documents = re.findall(doc_pattern, content, re.DOTALL)
            # Strip whitespace from each found document content
            documents = [doc.strip() for doc in documents if doc.strip()]
            if not documents:
                print(f"Warning: No documents found with pattern '### DOCUMENT ...' in {file_path}")
            return documents
        except FileNotFoundError:
            messagebox.showerror("File Error", f"File not found: {file_path}")
            return []
        except Exception as e:
            messagebox.showerror("File Error", f"Error loading documents: {e}")
            return []
        
    def _preprocess_document(self, doc_text):
        """Preprocesses a single document: clean, tokenize, remove stopwords."""
        if not self.tokenizer:
            messagebox.showerror("Preprocessing Error", "NLTK Tokenizer not initialized. Cannot preprocess.")
            return []
        # Remove special characters and non-alphabetic characters, keep spaces
        doc_text = re.sub(r"[^a-zA-Z\s]", "", doc_text, flags=re.IGNORECASE)
        # Convert to lowercase and strip whitespace
        doc_text = doc_text.lower().strip()
        # Tokenize
        tokens = self.tokenizer.tokenize(doc_text)
        # Filter out stopwords and short tokens
        filtered_tokens = [token for token in tokens if token not in self.stop_words and len(token) > 1]
        return filtered_tokens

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
        self.animator = HDPAnimation(topic_word_counts_history=None, max_iter=0, index_to_word=self.model_instance.index_to_word if self.model_instance else {})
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

        # Enable show_topics_button if topics are available and button is currently disabled
        if self.model_instance and \
           hasattr(self.model_instance, 'topic_word_counts') and \
           self.model_instance.topic_word_counts is not None and \
           hasattr(self.model_instance.topic_word_counts, 'shape') and \
           self.model_instance.topic_word_counts.shape[0] > 0:
            if self.show_topics_button.cget('state') == tk.DISABLED:
                self.show_topics_button.config(state=tk.NORMAL)
        # Optionally, you could add an else to disable it if topics disappear,
        # but typically they only grow or stabilize.
        # else:
        #     if self.show_topics_button.cget('state') == tk.NORMAL:
        #         self.show_topics_button.config(state=tk.DISABLED)
        
        if iteration == total_iterations -1: # Last iteration
            self.display_results_summary(self.model_instance, in_animation_frame=True)

    def run_algorithm_threaded(self):
        # Wrapper to run the algorithm in a new thread
        if HDP_LDA is None:
            messagebox.showerror("Error", "HDP_LDA model could not be imported. Cannot run algorithm.")
            return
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
        # This method contains the core logic of running HDP-LDA
        # It will be executed in a separate thread.
        try:
            alpha = self.alpha_slider.get()
            # Convert log scale values back to actual values
            gamma = 10 ** self.gamma_slider.get()
            eta = 10 ** self.eta_slider.get()
            max_iterations = int(self.max_iter_slider.get())

            print("Loading documents...")
            raw_documents = self._load_documents_from_file(self.documents_path)
            if not raw_documents:
                messagebox.showerror("Error", f"No documents loaded from {self.documents_path}.")
                self.master.after(0, self.run_button.config, {'state': tk.NORMAL})
                return
            
            print("Preprocessing documents...")
            tokenized_docs = [self._preprocess_document(doc) for doc in raw_documents]
            tokenized_docs = [doc for doc in tokenized_docs if doc]
            if not tokenized_docs:
                messagebox.showerror("Error", "Preprocessing resulted in no valid documents.")
                self.master.after(0, self.run_button.config, {'state': tk.NORMAL})
                return

            print("Initializing HDP-LDA model...")
            self.model_instance = HDP_LDA(alpha=alpha, gamma=gamma, eta=eta, W=1000, max_iter=max_iterations)
            
            print("Initializing vocabulary...")
            indexed_documents = self.model_instance.initialize_vocabulary(tokenized_docs)
            if self.model_instance.W == 0:
                messagebox.showerror("Error", "Vocabulary size is 0 after preprocessing.")
                self.master.after(0, self.run_button.config, {'state': tk.NORMAL})
                return
            indexed_documents = [doc for doc in indexed_documents if doc]
            if not indexed_documents:
                messagebox.showerror("Error", "No documents to process after indexing.")
                self.master.after(0, self.run_button.config, {'state': tk.NORMAL})
                return

            # Setup animation canvases now that model_instance is initialized
            self.master.after(0, self.setup_animation_canvases)

            print(f"Running HDP-LDA model ({len(indexed_documents)} documents)...")
            print(f"Parameters: alpha={alpha:.3f}, gamma={gamma:.6f}, eta={eta:.6f}")
            # Pass the callback to the run method
            self.model_instance.run(indexed_documents, update_callback=self.realtime_update_callback)
            
            print("HDP-LDA model execution finished.")

        except Exception as e:
            print(f"Error during HDP-LDA execution: {e}")
            messagebox.showerror("Algorithm Error", f"An error occurred: {e}")
        finally:
            # Re-enable run button in the main thread
            self.master.after(0, self.run_button.config, {'state': tk.NORMAL})
            # Enable show_topics_button if model ran successfully and has topics
            if self.model_instance and hasattr(self.model_instance, 'topic_word_counts') and \
               self.model_instance.topic_word_counts is not None and \
               self.model_instance.topic_word_counts.shape[0] > 0:
                self.master.after(0, self.show_topics_button.config, {'state': tk.NORMAL})
            else:
                self.master.after(0, self.show_topics_button.config, {'state': tk.DISABLED})

    def display_results_summary(self, model, in_animation_frame=False):
        # If not in animation frame, clear the whole plot area
        if not in_animation_frame:
            for widget in self.plot_area_frame.winfo_children():
                widget.destroy()
            target_frame = self.plot_area_frame
        else:
            # If called after animation, we might want to add text below or clear one of the plots
            # For now, let's assume it's called at the end and we can just print to console
            # or add a small status label if there's space.
            print("Final summary (also view convergence plots saved by model):")
            target_frame = None # Don't add to GUI if animation is primary

        if model is None: return

        num_topics_discovered = "N/A"
        if hasattr(model, 'topic_word_counts') and model.topic_word_counts is not None and model.topic_word_counts.shape[0] > 0:
            num_topics_discovered = model.topic_word_counts.shape[0]
        elif hasattr(model, 'metrics') and model.metrics['num_topics']:
             num_topics_discovered = model.metrics['num_topics'][-1]


        summary_text = f"Algorithm Finished.\nDiscovered Topics: {num_topics_discovered}\n"
        if hasattr(model, '_plot_convergence'):
             summary_text += "Convergence plots saved to 'hdp_lda_convergence.png'.\n\n"
        summary_text += "Top words per topic (first 5 topics, top 5 words):\n"

        try:
            if hasattr(model, 'get_topic_distributions') and hasattr(model, 'index_to_word') and \
               hasattr(model, 'topic_word_counts') and model.topic_word_counts is not None and model.topic_word_counts.shape[0] > 0:
                topic_distributions = model.get_topic_distributions()
                for topic_idx, topic_dist in enumerate(topic_distributions[:5]):
                    if topic_idx >= num_topics_discovered : break
                    top_word_indices = topic_dist.argsort()[-5:][::-1]
                    top_words = [model.index_to_word.get(idx, "?") for idx in top_word_indices]
                    summary_text += f"  Topic {topic_idx}: {', '.join(top_words)}\n"
            elif num_topics_discovered == 0 or num_topics_discovered == "N/A":
                 summary_text += "  No topics were discovered or details unavailable."
            else:
                summary_text += "  Topic details not available."
        except Exception as e:
            summary_text += f"  Error retrieving topic details: {e}"
        
        print(summary_text) # Print to console for now if in_animation_frame
        if target_frame:
            Label(target_frame, text=summary_text, justify=tk.LEFT, anchor=tk.NW).pack(padx=10, pady=10, fill=tk.BOTH, expand=True)

    def show_topic_details_window(self):
        if not self.model_instance or not hasattr(self.model_instance, 'get_topic_distributions') or \
           not hasattr(self.model_instance, 'topic_word_counts') or \
           self.model_instance.topic_word_counts is None or \
           self.model_instance.topic_word_counts.shape[0] == 0:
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

        num_topics = self.model_instance.topic_word_counts.shape[0]
        for i in range(num_topics):
            self.topic_listbox.insert(tk.END, f"Topic {i}")

        self.topic_listbox.bind("<<ListboxSelect>>", self.on_topic_select_display)

    def on_topic_select_display(self, event):
        if not event.widget.curselection():
            return
            
        selected_index_tuple = event.widget.curselection()
        if not selected_index_tuple:
            return 
        
        actual_index = selected_index_tuple[0]
        topic_idx = actual_index 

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

if __name__ == '__main__':
    root_test = tk.Tk()
    # Initialize NLTK resources for standalone test
    try:
        nltk.download('stopwords', quiet=True)
    except Exception as e:
        print(f"NLTK download failed in test: {e}")
    gui_test = HDPGui(root_test)
    root_test.mainloop()