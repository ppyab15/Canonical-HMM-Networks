"""Within-session subject-by-subject correlations without subject 5.

Repeats within_session_correlations.py with subject 5 (sub-005, an outlier in the
PSD matrices) removed. Each matrix entry only depends on the two subjects being
correlated, so dropping subject 5's row and column from the saved 15x15 matrices
gives exactly the same result as recomputing with 14 subjects.

Run within_session_correlations.py first: this script reads its matrices from
hmm_8state_correct_annotations/response2reviewers_outputs/same_scan_corrs_outputs/
and saves everything to
hmm_8state_correct_annotations/response2reviewers_outputs/same_scan_corrs_no_sub5_outputs/

Run with the annasenv1 conda env:
    conda activate annasenv1
    python within_session_correlations_no_sub5.py
"""

import os

import numpy as np

from within_session_correlations import plot_within_mats, session_replication

ANALYSES = ["trial_timecourses", "summary_stats", "psds", "transition_probs"]
LABELS = ["OPM1_OPM1", "OPM2_OPM2", "SQUID1_SQUID1", "SQUID2_SQUID2"]
N_SUBJECTS = 15
DROP_INDEX = 4  # subject 5 (sub-005) in the paper's 1-15 numbering
TICK_LABELS = [i for i in range(1, N_SUBJECTS + 1) if i != DROP_INDEX + 1]  # 1-4, 6-15


def drop_subject(mat, index):
    assert mat.shape == (N_SUBJECTS, N_SUBJECTS), f"expected {N_SUBJECTS}x{N_SUBJECTS}, got {mat.shape}"
    return np.delete(np.delete(mat, index, axis=0), index, axis=1)


def main():
    base = "/rdrives/DRS-foundation-brain/zoe_data/BIDS"
    deriv = f"{base}/derivatives_anna_01042026"
    r2r_dir = f"{deriv}/hmm_8state_correct_annotations/response2reviewers_outputs"
    in_dir = f"{r2r_dir}/same_scan_corrs_outputs"
    out_dir = f"{r2r_dir}/same_scan_corrs_no_sub5_outputs"
    os.makedirs(out_dir, exist_ok=True)

    rows = ["analysis\tmodality\tr\tn_pairs"]
    for name in ANALYSES:
        mats = {}
        for label in LABELS:
            mats[label] = drop_subject(np.load(f"{in_dir}/{name}_{label}.npy"), DROP_INDEX)
            np.save(f"{out_dir}/{name}_{label}.npy", mats[label])
        plot_within_mats(mats, f"{out_dir}/corr_within_{name}.png", 
                         tick_labels=TICK_LABELS, tick_labelsize=9)

        # does the between-subject similarity structure replicate across sessions?
        rows += session_replication(mats, name, out_dir)

    with open(f"{out_dir}/matrix_corr.tsv", "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"Saved {out_dir}/matrix_corr.tsv")


if __name__ == "__main__":
    main()
