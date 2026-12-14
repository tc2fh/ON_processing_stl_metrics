"""Vessel tracing toolkit: semi-automatic tracing of the optic nerve's vessels in the Imaris image.

An agent looks at rendered views (views.py) of a project's image (volume.py) and decides what is a vessel; pure
geometry functions (geometry.py) find candidate tubes, snap points to centre lines and trace paths between waypoints;
a SQLite store (store.py) keeps every segment, join, open end, candidate disposition and block with the job that wrote
it; score.py compares accepted traces with the hand-traced tree; cli.py ties the modules into one command line
(`python -m vessel_trace`). Coordinates are um (x, y, z) in the frame of the image file. See docs/vessel_trace_spec.md.
"""
