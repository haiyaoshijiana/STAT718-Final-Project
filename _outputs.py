"""Export experiment tables, figures, and a compact run summary."""

import errno
import io
import json
import os
import tempfile
import warnings
from pathlib import Path


class OutputWriter:
    def __init__(self, output_dir, experiment):
        self.path = Path(output_dir).resolve()
        self.path.mkdir(parents=True, exist_ok=True)
        self.tables_dir = self.path / "tables"
        self.figures_dir = self.path / "figures"
        self.tables_dir.mkdir(exist_ok=True)
        self.figures_dir.mkdir(exist_ok=True)
        self.tables = []
        self.figures = 0
        self.figure_files = []
        self.experiment = experiment

    def stage(self, number, title):
        print(f"\n[{self.experiment}] {number}/4 {title}", flush=True)

    def progress(self, phase, scenario):
        print(f"[{self.experiment}] {phase}: {scenario}", flush=True)

    def display(self, frame, name):
        target = self.tables_dir / f"display_{name}.csv"
        frame.to_csv(target)
        self.tables.append(target.relative_to(self.path).as_posix())
        print(f"\n[{self.experiment}] {name} ({len(frame)} rows)", flush=True)
        print(frame.to_string(), flush=True)

    def save_figure(self):
        import matplotlib.pyplot as plt

        figure = plt.gcf()
        temporary = None
        try:
            # Render in memory so the image encoder never opens an existing destination.
            buffer = io.BytesIO()
            figure.savefig(buffer, format="png")
            number = self.figures + 1
            target = self.figures_dir / f"figure_{number:02d}.png"
            descriptor, name = tempfile.mkstemp(prefix=f".figure_{number:02d}_", suffix=".png", dir=self.figures_dir)
            temporary = Path(name)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(buffer.getvalue())
            try:
                # Replace a completed image atomically instead of truncating the old file.
                os.replace(temporary, target)
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EPERM, errno.EINVAL, errno.EBUSY):
                    raise
                # Windows viewers can lock the old image; keep the new image under a unique name.
                suffix = temporary.stem.removeprefix(f".figure_{number:02d}_")
                target = self.figures_dir / f"figure_{number:02d}_{suffix}.png"
                os.replace(temporary, target)
                warnings.warn(
                    f"Could not overwrite figure_{number:02d}.png ({exc}); saved {target.name} instead.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            self.figures = number
            self.figure_files.append(target.relative_to(self.path).as_posix())
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            plt.close(figure)

    def finish(self, frames):
        table_files = list(self.tables)
        for name, frame in frames.items():
            target = self.tables_dir / f"{name}.csv"
            frame.to_csv(target, index=frame.index.name is not None)
            table_files.append(target.relative_to(self.path).as_posix())
        summary = {
            "experiment": self.experiment,
            "evaluation_rows": len(frames["results"]),
            "table_files": table_files,
            "figure_files": self.figure_files,
        }
        (self.path / "run_summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"\n[{self.experiment}] Complete: {len(frames['results'])} evaluation records, "
            f"{len(table_files)} CSV tables, {len(self.figure_files)} PNG figures.\n"
            f"[{self.experiment}] Saved to {self.path}",
            flush=True,
        )
