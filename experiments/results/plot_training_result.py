"""
Plot train/test accuracy per epoch from an EpochLog file (see diffusion_net.utils.EpochLog).

    python plot_training_result.py classification_shrec11-xyz-original.log

The name is looked up in experiments/results/epoch_logs/ unless it is an existing path.
A log file holds one block per run (each starts with a "=== <time>  python <cmd>" header);
the most recent run is plotted.
"""

import os
import re
import sys

import plotly.graph_objects as go

EPOCH_LOGS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "epoch_logs")

HEADER_RE = re.compile(r"^=== (.*)$")
# Written by EpochLog.write in classification_shrec11 / human_segmentation_original / rna_mesh_segmentation:
#   "Epoch {} - Train overall: {:06.3f}%  Test overall: {:06.3f}%"
EPOCH_RE = re.compile(r"^Epoch (\d+) - Train overall: ([\d.]+)%\s+Test overall: ([\d.]+)%")


def parse_runs(path):
    """Return a list of runs: (header, [(epoch, train_acc, test_acc), ...])."""
    runs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            m = HEADER_RE.match(line)
            if m:
                runs.append((m.group(1), []))
                continue
            m = EPOCH_RE.match(line)
            if m:
                if not runs:  # epoch lines without a header
                    runs.append(("", []))
                runs[-1][1].append((int(m.group(1)), float(m.group(2)), float(m.group(3))))
    return [r for r in runs if r[1]]


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python plot_training_result.py <log file name>")

    path = sys.argv[1]
    if not os.path.exists(path):
        path = os.path.join(EPOCH_LOGS_DIR, sys.argv[1])
    if not os.path.exists(path):
        sys.exit("log file not found: " + sys.argv[1])

    runs = parse_runs(path)
    if not runs:
        sys.exit("no 'Epoch N - Train overall: ...% Test overall: ...%' lines in " + path)

    header, rows = runs[-1]
    epochs, train_acc, test_acc = zip(*rows)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=train_acc, mode="lines+markers", name="Train accuracy"))
    fig.add_trace(go.Scatter(x=epochs, y=test_acc, mode="lines+markers", name="Test accuracy"))
    fig.update_layout(
        title="{}<br><sup>{}</sup>".format(os.path.basename(path), header),
        xaxis_title="Epoch",
        yaxis_title="Accuracy (%)",
        yaxis_range=[0, 100],
        hovermode="x unified",
        template="plotly_white",
    )
    fig.show()


if __name__ == "__main__":
    main()
