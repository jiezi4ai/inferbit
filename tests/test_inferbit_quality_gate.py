"""Unit tests for scripts/benchmarks/inferbit_quality_gate.py."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "benchmarks" / "inferbit_quality_gate.py"
SPEC = importlib.util.spec_from_file_location("inferbit_quality_gate", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


SAMPLE_PERPLEXITY_OUTPUT = """
====== Perplexity statistics ======
Mean PPL(Q)                   :   2.718798 ±   0.061528
Mean PPL(base)                :   2.718005 ±   0.061497
====== KL divergence statistics ======
Mean    KLD:   0.007136 ±   0.000382
Maximum KLD:   1.692732
====== Token probability statistics ======
RMS Δp    :  2.576 ± 0.136 %
Same top p: 97.339 ± 0.178 %
"""


def test_parse_real_perplexity_kld_output() -> None:
    metrics = gate.parse_perplexity_kld(SAMPLE_PERPLEXITY_OUTPUT)
    assert metrics["mean_kld"] == pytest.approx(0.007136)
    assert metrics["mean_kld_se"] == pytest.approx(0.000382)
    assert metrics["max_kld"] == pytest.approx(1.692732)
    assert metrics["same_top1_pct"] == pytest.approx(97.339)
    assert metrics["same_top1_se"] == pytest.approx(0.178)
    assert metrics["ppl"] == pytest.approx(2.718798)
    assert metrics["ppl_base"] == pytest.approx(2.718005)


def test_parse_ascii_plus_minus_format() -> None:
    metrics = gate.parse_perplexity_kld("Mean KLD: 0.00551 +/- 0.00018\nSame top p: 97.92%\n")
    assert metrics["mean_kld"] == pytest.approx(0.00551)
    assert metrics["same_top1_pct"] == pytest.approx(97.92)


def test_validate_http_url_rejects_non_http() -> None:
    assert gate.validate_http_url("http://127.0.0.1:8080/") == "http://127.0.0.1:8080"
    with pytest.raises(ValueError):
        gate.validate_http_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        gate.validate_http_url("ftp://127.0.0.1:8080")


def test_find_first_diff() -> None:
    assert gate.find_first_diff("hello", "hello") == -1
    assert gate.find_first_diff("hello", "hezlo") == 2
    assert gate.find_first_diff("hello", "hello!") == 5


def test_cmd_diff(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ra = tmp_path / "a.json"
    rb = tmp_path / "b.json"
    ra.write_text(json.dumps({"metrics": {"mean_kld": 0.0071, "same_top1_pct": 97.34}}), encoding="utf-8")
    rb.write_text(json.dumps({"metrics": {"mean_kld": 0.0068, "same_top1_pct": 97.50}}), encoding="utf-8")
    args = gate.build_parser().parse_args(["diff", str(ra), str(rb)])
    rc = gate.cmd_diff(args)
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["delta"]["mean_kld"]["diff"] == pytest.approx(-0.0003)
    assert out["delta"]["same_top1_pct"]["diff"] == pytest.approx(0.16)
