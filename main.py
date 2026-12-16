import tkinter as tk
from gui.app import BlockMeshGUI


def main():
    root = tk.Tk()
    BlockMeshGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
