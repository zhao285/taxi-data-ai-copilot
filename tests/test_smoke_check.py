from __future__ import annotations

import smoke_check


def test_offline_smoke_check_passes():
    passed, failed = smoke_check.run_checks()
    assert failed == []
    assert len(passed) >= 20
