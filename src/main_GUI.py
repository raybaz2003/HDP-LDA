import tkinter as tk
from Anim.HDPGui import HDPGui # Adjusted import path

if __name__ == '__main__':
    root = tk.Tk()
    gui = HDPGui(root)
    root.mainloop()