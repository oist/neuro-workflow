# Jupyter privacy notice (this Lab)

The file browser hides other people's **private** project folders in this space.

That hide is **visual only**. The kernel and terminal can still see every path
that is mounted in this Lab. Do not treat JupyterLab as a security boundary
inside your group (project or community).

Isolation **between** the project Lab and the community Lab is one-way:

- The community Lab cannot see the project space.
- The project Lab mounts every community project read-only under
  `codes-community/`. The file browser lists only the public ones, but code in
  the project Lab can read all of them, **including private community
  projects**. Nothing in the project Lab can change community files.
