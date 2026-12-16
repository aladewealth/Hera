#!/usr/bin/env bash
# Source this for headless offscreen rendering on a machine without system EGL/OSMesa and without root.
# It points MuJoCo at a user-space Mesa (conda-forge `mesalib`) installed with micromamba:
#   micromamba create -p "$HERA_MESA" -c conda-forge mesalib
# On a normal Linux box with GPU drivers or `apt install libegl1 libosmesa6`, just `export MUJOCO_GL=egl` (or osmesa).
HERA_MESA="${HERA_MESA:-/workspace/work/.tools/mesa}"
export LD_LIBRARY_PATH="$HERA_MESA/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export __EGL_VENDOR_LIBRARY_DIRS="$HERA_MESA/share/glvnd/egl_vendor.d"
export EGL_PLATFORM=surfaceless
export MUJOCO_GL=egl
