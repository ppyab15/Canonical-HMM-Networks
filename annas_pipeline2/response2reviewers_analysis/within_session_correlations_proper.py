"""Within-session subject-by-subject correlations, combined into one matrix per modality.

Response-to-reviewers version of annas_pipeline2/calc_and_plot_correlations.py,
using the HMM outputs in hmm_8state_correct_annotations/ (run apply_chmm.py first):
1. epoch each session's stc into trials and load summary stats / PSDs exactly as
   in calc_and_plot_correlations.py (its functions are imported, not copied)
2. for each modality (OPM, SQUID) build one subject-by-subject matrix using trial
   timecourses, summary stats, state PSDs and transition probabilities:
     - lower triangle [i, j], i > j: sub i session 1 vs sub j session 1
     - upper triangle [i, j], i < j: sub i session 2 vs sub j session 2
     - diagonal [i, i]:              sub i session 1 vs sub i session 2
3. permutation p-values for mean(diagonal) - mean(off diagonal) of each matrix,
   exactly as in diag_diff_pvals.py (its functions are imported, not copied)

All outputs are saved to
hmm_8state_correct_annotations/response2reviewers_outputs/same_scan_corrs_outputs/
(corr_within_<analysis>.png, diag_diff_pvals.tsv, diag_diffs_with_pvals/)

Run with the annasenv1 conda env:
    conda activate annasenv1
    python within_session_correlations_proper.py
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from calc_and_plot_correlations import (  # noqa: E402
    MATRIX_TICK_LABELS,
    TRIAL_CHANNELS,
    corr_per_row_mean,
    cross_corr,
    load_session,
    load_summary_stats,
    mean_and_spread,
    trans_rowwise_mean_corr,
)
from diag_diff_pvals import (  # noqa: E402
    N_SHUFFLES,
    diag_diff,
    plot_diag_diff,
    shuffled_diag_diffs,
    two_sided_pval,
)


# ------------------------------------------------------------------------------
# COMBINED WITHIN-SESSION MATRIX
# ------------------------------------------------------------------------------

def combined_matrix(ses1, ses2, corr_fn):
    """Session 1 vs session 1 below the diagonal, session 2 vs session 2 above it,
    and each subject's session 1 vs session 2 on the diagonal."""
    mat = np.tril(cross_corr(ses1, ses1, corr_fn), -1) + np.triu(cross_corr(ses2, ses2, corr_fn), 1)
    np.fill_diagonal(mat, [corr_fn(a, b) for a, b in zip(ses1, ses2)])
    return mat


def plot_within_mats(mats, pvals, name, filename, tick_labels=MATRIX_TICK_LABELS, tick_labelsize=12):
    """Plot the OPM and SQUID combined matrices side by side with a shared colourbar."""
    all_vals = np.concatenate([m.ravel() for m in mats.values()])
    vmax = np.ceil(np.nanmax(all_vals) * 10) / 10
    vmin = np.floor(np.nanmin(all_vals) * 10) / 10

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
    fig.subplots_adjust(wspace=0.3, right=0.86)
    cbar_ax = fig.add_axes([0.89, 0.225, 0.02, 0.5])  # [left, bottom, width, height]

    for ax, (modality, mat) in zip(axes, mats.items()):
        im = ax.imshow(mat, cmap='viridis', vmin=vmin, vmax=vmax)

        n = mat.shape[0]
        diag_mean, diag_range = mean_and_spread(np.diag(mat))
        off_mean, off_range = mean_and_spread(mat[~np.eye(n, dtype=bool)])
        diag_off_diff = diag_mean - off_mean
        p = pvals[modality]
        print(f"{name} {modality}: average correlation margin = {diag_off_diff:.3f}, p = {p:.2e}")
        ax.set_title(
            #f"{modality}\nWithin-subject correlation: {diag_mean:.3f} ± {diag_range:.3f}\n"
            #f"Between-subject correlation: {off_mean:.3f} ± {off_range:.3f}\n"
            f"Average correlation margin: {diag_off_diff:.3f} (p = {p:.2e})",
            fontsize=12,
        )
        ax.set_xlabel(modality, fontsize=14)
        ax.set_ylabel(modality, fontsize=14)
        ax.text(0.03, 0.03, f"{modality} 1 vs {modality} 1", transform=ax.transAxes, ha='left', va='bottom',
                fontsize=11, color='white')
        ax.text(0.97, 0.97, f"{modality} 2 vs {modality} 2", transform=ax.transAxes, ha='right', va='top',
                fontsize=11, color='white')

        ax.set_xticks(np.arange(n))
        ax.set_yticks(np.arange(n))
        ax.set_xticklabels(tick_labels)
        ax.set_yticklabels(tick_labels)
        ax.tick_params(axis='both', labelsize=tick_labelsize)

        # mark row-wise maxima
        for i in range(n):
            ax.scatter(np.nanargmax(mat[i, :]), i, color='red', marker='.', s=8, linewidths=2)

    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label('Pearson r', fontsize=14)
    cbar.ax.tick_params(labelsize=12)

    fig.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved {filename}")


# ------------------------------------------------------------------------------
# MAIN
# ------------------------------------------------------------------------------

def main():
    # defining universal file locations
    base = "/rdrives/DRS-foundation-brain/zoe_data/BIDS"
    deriv = f"{base}/derivatives_anna_01042026"
    hmm_dir = f"{deriv}/hmm_8state_correct_annotations"
    out_dir = f"{hmm_dir}/response2reviewers_outputs/same_scan_corrs_outputs"
    pval_figs_dir = f"{out_dir}/diag_diffs_with_pvals"
    os.makedirs(pval_figs_dir, exist_ok=True)

    SUBJECTS = ['001', '002', '003', '004', '005', '006', '007', '009',
                '010', '011', '012', '013', '014', '015', '016']
    SESSIONS = {"opm": ["001", "002"], "squid": ["003", "004"]}  # session 1, session 2
    task, run = "braille", "001"

    def session_id(subject, session):
        return f"sub-{subject}_ses-{session}_task-{task}_run-{run}"

    # LOAD STCS, EPOCH AND AVERAGE OVER TRIALS ---------------------------------
    # everything below is indexed [group][session index 0/1][subject index]
    trial_tcs, trans_probs, fingerprints, psds = {}, {}, {}, {}

    for group, sessions in SESSIONS.items():
        trial_tcs[group], trans_probs[group] = [], []
        fingerprints[group], psds[group] = [], []

        for session in sessions:
            ids = [session_id(s, session) for s in SUBJECTS]
            tcs, tps = [], []
            for id in ids:
                stc_fif = f"{hmm_dir}/{group}/stc/{id}_stc-raw.fif"
                tc, tp, n_events, n_kept, reasons = load_session(stc_fif, TRIAL_CHANNELS[group])
                tcs.append(tc)
                tps.append(tp)
                print(f"{id}: {n_kept}/{n_events} epochs kept {reasons if reasons else ''}")
            trial_tcs[group].append(tcs)
            trans_probs[group].append(tps)

            fp, psd = load_summary_stats(f"{hmm_dir}/{group}", ids)
            fingerprints[group].append(list(fp))
            psds[group].append(list(psd))

    # CORRELATIONS -------------------------------------------------------------
    analyses = {
        # name: (features, correlation function)
        "trial_timecourses": ({g: [[tc.T for tc in s] for s in trial_tcs[g]] for g in SESSIONS},
                              corr_per_row_mean),  # per state over time, mean over states
        "summary_stats": (fingerprints, corr_per_row_mean),  # per measure over states, mean over measures
        "psds": (psds, corr_per_row_mean),  # per state over frequency, mean over states
        "transition_probs": (trans_probs, trans_rowwise_mean_corr),  # per state row, mean over rows
    }

    rng = np.random.default_rng(0)
    rows = ["analysis\tmodality\tdiag_diff\tnull_mean\tnull_sd\tp_two_sided"]

    for name, (features, corr_fn) in analyses.items():
        mats = {"OPM": combined_matrix(features["opm"][0], features["opm"][1], corr_fn),
                "SQUID": combined_matrix(features["squid"][0], features["squid"][1], corr_fn)}

        # PERMUTATION P-VALUES (as in diag_diff_pvals.py) ----------------------
        results = {}
        for modality, mat in mats.items():
            observed = diag_diff(mat)
            null = shuffled_diag_diffs(mat, N_SHUFFLES, rng)
            p = two_sided_pval(observed, null)
            results[modality] = (observed, null, p)
            rows.append(f"{name}\t{modality}\t{observed:.4f}\t{null.mean():.4f}\t{null.std():.4f}\t{p:.2e}")

        # shared x-range over OPM and SQUID, padded by 5%
        all_vals = np.concatenate([np.append(null, observed) for observed, null, _ in results.values()])
        xmin, xmax = all_vals.min(), all_vals.max()
        pad = 0.05 * (xmax - xmin)
        xlim = (xmin - pad, xmax + pad)

        for modality, (observed, null, p) in results.items():
            plot_diag_diff(null, observed, p, xlim, f"{name}_{modality}",
                           f"{pval_figs_dir}/{name}_{modality}_diag_diff_with_pval.png")

        plot_within_mats(mats, {m: r[2] for m, r in results.items()}, name,
                         f"{out_dir}/corr_within_{name}.png")

    with open(f"{out_dir}/diag_diff_pvals.tsv", "w") as f:
        f.write("\n".join(rows) + "\n")
    print(f"Saved {out_dir}/diag_diff_pvals.tsv")


if __name__ == "__main__":
    main()
