# safe_mne_plot.py
# -----------------
# Python script to open a raw FIF file in a full interactive MNE Qt window

# 1️⃣ Imports
import os
import mne  # for reading and plotting FIF files

# -------------------------
# 2️⃣ Safe environment settings (Linux / Ubuntu 24.04)
os.environ["QT_QPA_PLATFORM"] = "xcb"      # use X11 instead of Wayland
os.environ["QT_OPENGL"] = "software"       # software rendering

# -------------------------
# 3️⃣ Force MNE to use Qt backend for full interactive window
mne.viz.set_browser_backend("qt")

# -------------------------
# 4️⃣ Path to your raw FIF file
fif_file = "/rdrives/DRS-foundation-brain/zoe_data/BIDS/derivatives_anna_old/derivatives_anna_opm_5/preprocessed/sub-001_ses-001_task-braille_run-001_preproc-raw.fif"

# Load the raw data
raw = mne.io.read_raw_fif(fif_file, preload=True)

# Optional: crop to reduce memory if the file is very long
# raw = raw.crop(tmax=300)  # first 5 minutes

# -------------------------
# 5️⃣ Plot full interactive Qt window
# Scroll, mark bad segments, zoom, etc.
raw.plot(
    n_channels=50,      # reduce if file is very large
    duration=10,        # seconds per page
    show_scrollbars=True
)