import sys

from pinn import cli, report


def test_cli_handles_reports_without_summary(monkeypatch, capsys):
    monkeypatch.setattr(report, "t3", lambda: {"cases": []})
    monkeypatch.setattr(sys, "argv", ["pinn", "report", "3"])
    cli.main()
    assert "t3.json" in capsys.readouterr().out
