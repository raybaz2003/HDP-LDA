import tkinter as tk

from .app import HDPGui


def main():
    root = tk.Tk()
    HDPGui(root)
    root.mainloop()


if __name__ == "__main__":
    main()
