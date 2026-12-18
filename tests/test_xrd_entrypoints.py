from unittest.mock import Mock, patch

import pytest

from scripts import runner, worker


@pytest.mark.parametrize("module", [runner, worker], ids=["runner", "worker"])
def test_xrd_export_receives_calibrations_and_reports_failure(module, tmp_path):
    config = tmp_path / "calib.toml"
    config.write_text(
        '[VAREX]\nponi = "detector.poni"\ncalibration = "panels.hexrd"\n'
        'projection = "target.hexrd"\n'
    )
    pool = Mock()
    varex_future = Mock()
    varex_future.result.side_effect = ValueError("Invalid VAREX geometry")
    pool.submit.side_effect = [Mock(), varex_future]
    with patch.object(module, "ProcessPoolExecutor") as executor:
        executor.return_value.__enter__.return_value = pool
        with pytest.raises(ValueError, match="Invalid VAREX geometry"):
            if module is runner:
                module.process(6659, 51, tmp_path, config)
            else:
                module.executor(6659, 51, config, tmp_path)

    run_dir = "r0051" if module is runner else "run_0051_0100/run_0051"
    pool.submit.assert_any_call(
        module.save_xrd_run,
        6659,
        51,
        output=tmp_path / run_dir / "VAREX",
        poni="detector.poni",
        source="panels.hexrd",
        target="target.hexrd",
    )


def test_runner_reports_partial_visar_failure(tmp_path):
    config = tmp_path / "calib.toml"
    config.write_text(
        '[VAREX]\nponi = "detector.poni"\ncalibration = "panels.hexrd"\n'
        'projection = "target.hexrd"\n'
    )
    with patch.object(runner, "ProcessPoolExecutor") as executor:
        pool = executor.return_value.__enter__.return_value
        visar, varex = Mock(), Mock()
        visar.result.return_value = (("KEPLER1",), ("VISAR_1w", "VISAR_2w"))
        pool.submit.side_effect = [visar, varex]
        with pytest.raises(RuntimeError, match="VISAR_1w, VISAR_2w"):
            runner.process(6659, 51, tmp_path, config)
        varex.result.assert_called_once()
