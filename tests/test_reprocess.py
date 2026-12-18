import os
import shlex
import shutil
import subprocess
import sys

import pytest

from scripts import reprocess


@pytest.fixture
def script(tmp_path):
    """Run the actual launcher with an isolated single-run command."""
    launcher = shutil.copy(reprocess.__file__, tmp_path / "reprocess.py")
    (tmp_path / "runner.py").write_text(
        """import sys
print(*sys.argv[1:], sep="\\n")
sys.exit(1 if sys.argv[2] == "17" else 0)
"""
    )
    return [sys.executable, launcher]


def test_preview_selection(script, tmp_path):
    runs = tmp_path / "runs.txt"
    runs.write_text("4-6\n0011,9\n")
    output = tmp_path / "out"
    result = subprocess.run(
        [*script, "6659", output, "5", f"@{runs}", "11", "--dry-run"],
        text=True,
        capture_output=True,
        check=True,
    )
    commands = [shlex.split(line) for line in result.stdout.splitlines()]
    assert [cmd[3] for cmd in commands] == ["5", "4", "6", "11", "9"]
    assert not output.exists()


@pytest.mark.parametrize("bad", ["0", "7-2", "1--5", "1,", "4x", "6-7-8"])
def test_invalid_selection_before_launch(tmp_path, bad):
    with pytest.raises(SystemExit) as exc:
        reprocess.main(["6659", str(tmp_path / "out"), "1", bad])
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


def test_local_failure_does_not_skip_other_runs(script, tmp_path):
    output = tmp_path / "out"
    result = subprocess.run(
        [*script, "6659", output, "17-19", "18", "--jobs", "2"],
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Failed runs: 17" in result.stderr
    for run in (17, 18, 19):
        log = output / "logs" / f"r{run:04}.log"
        assert log.read_text().splitlines()[1:] == ["6659", str(run), str(output)]


def test_slurm_array(script, tmp_path):
    output = tmp_path / "output dir"
    config = tmp_path / "user's config.toml"
    config.touch()
    sbatch = tmp_path / "sbatch"
    sbatch.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\ncat > job.sh\nexit 7\n')
    sbatch.chmod(0o755)
    cmd = [
        *script,
        "9316",
        output,
        "2001,17",
        "2001",
        "--jobs",
        "1",
        "--cluster",
        "mycluster",
        "--partition",
        "cpu",
        "--config",
        config,
    ]
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}")
    preview = subprocess.run(
        [*cmd, "--dry-run"],
        cwd=tmp_path,
        env=env,
        check=True,
        text=True,
        capture_output=True,
    )
    job = tmp_path / "job.sh"
    assert not output.exists() and not job.exists()
    result = subprocess.run(
        cmd, cwd=tmp_path, env=env, text=True, capture_output=True, check=False
    )
    assert result.returncode == 7
    assert "--array=0-1%1" in result.stdout
    assert "--clusters=mycluster" in result.stdout
    assert "--partition=cpu" in result.stdout
    assert job.read_text() in preview.stdout

    for index, run in enumerate([2001, 17]):
        status = subprocess.run(
            ["bash", job], check=False, env=dict(env, SLURM_ARRAY_TASK_ID=str(index))
        )
        assert status.returncode == index
        log = output / "logs" / f"r{run:04}.log"
        assert log.read_text().splitlines()[1:] == [
            "9316",
            str(run),
            str(output),
            "--config",
            str(config),
        ]


def test_large_array_last_slice(script, tmp_path):
    output = tmp_path / "out"
    result = subprocess.run(
        [*script, "6659", output, "1-1001", "--cluster", "maxwell", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    command, job = result.stdout.split("\n", 1)
    assert "--array=0-500%2" in command
    subprocess.run(
        ["bash"],
        input=job,
        text=True,
        check=True,
        env=dict(os.environ, SLURM_ARRAY_TASK_ID="500"),
    )
    assert [p.name for p in (output / "logs").iterdir()] == ["r1001.log"]
