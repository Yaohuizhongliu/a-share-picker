import json

import pandas as pd

from ashare_picker.cloud_pipeline import _parse_tencent_price_payload, clean_price_frame


def test_tencent_jsonp_parser_normalizes_units_and_columns():
    symbol = "sz000001"
    row = ["2026-09-30", "10.00", "10.20", "10.30", "9.90", "1234", "x", "1.2", "5678"]
    text = "kline_day2026=" + json.dumps({"data": {symbol: {"day": [row]}}})
    parsed = _parse_tencent_price_payload(text, symbol)
    cleaned = clean_price_frame(
        parsed, pd.Timestamp("2026-09-01"), pd.Timestamp("2026-09-30")
    )
    assert list(cleaned.columns) == [
        "date", "open", "high", "low", "close", "volume", "amount"
    ]
    assert cleaned.iloc[0]["close"] == 10.20
    assert cleaned.iloc[0]["volume"] == 123400
    assert cleaned.iloc[0]["amount"] == 56780000


def test_daily_calendar_resolves_holiday_and_market_close(monkeypatch):
    from ashare_picker import cloud_pipeline as pipeline

    calendar = pd.DataFrame({"trade_date": ["2026-09-30", "2026-10-08", "2026-10-09"]})
    monkeypatch.setattr(pipeline.ak, "calendar_trade_date_hist_sina", lambda: calendar, raising=False)

    for date, expected in [
        ("2026-10-01 16:30", "2026-09-30"),
        ("2026-10-08 14:59", "2026-09-30"),
        ("2026-10-08 16:30", "2026-10-08"),
    ]:
        now = pd.Timestamp(date)
        assert pipeline.expected_market_session(now.normalize(), now) == pd.Timestamp(expected)


def test_daily_calendar_rejects_a_provider_that_lags_the_requested_date(monkeypatch):
    import pytest
    from ashare_picker import cloud_pipeline as pipeline

    calendar = pd.DataFrame({"trade_date": ["2026-09-30"]})
    monkeypatch.setattr(pipeline.ak, "calendar_trade_date_hist_sina", lambda: calendar, raising=False)
    with pytest.raises(RuntimeError, match="Trading calendar does not cover"):
        pipeline.expected_market_session(pd.Timestamp("2026-10-08"), pd.Timestamp("2026-10-08 16:30"))


def test_cli_daily_blocks_stale_data_before_writing_then_splits_dates(monkeypatch, tmp_path):
    import sys
    from ashare_picker import cloud_pipeline as pipeline

    old = pd.Timestamp("2026-09-30")
    latest = pd.Timestamp("2026-10-08")
    config = tmp_path / "daily.yml"
    output = tmp_path / "report"
    config.write_text(
        f"period: {{start: '2026-07-01', end: '2026-09-30'}}\n"
        f"download: {{}}\noutput: {{directory: {output}}}\n",
        encoding="utf-8",
    )
    output.mkdir()
    previous = output / "report.md"
    previous.write_text("previous publication", encoding="utf-8")
    meta = pd.DataFrame({
        "code": ["600001", "000001", "000002", "000003", "000004", "000005"],
        "exchange": ["上海", "深圳", "深圳", "深圳", "深圳", "深圳"],
    })

    def fetch(*, as_of, **kwargs):
        assert as_of == latest
        prices = {
            code: pd.DataFrame({"date": [old, latest] if code in current else [old]})
            for code in meta["code"]
        }
        return meta, prices, []

    def candidate_inputs(metadata, prices, weekly, cfg):
        assert list(prices) == ["600001", "000001", "000002", "000003", "000004"]
        return pd.DataFrame()

    def historical_inputs(metadata, prices, cfg, start, end):
        assert end == old
        assert set(prices) == set(meta["code"])
        assert all(bars["date"].max() == old for bars in prices.values())
        return pd.DataFrame(), pd.DataFrame()

    def write(output_dir, metadata, prices, weekly, candidates, recommendations, trades, summary,
              errors, as_of, study_start, study_end, run_date):
        assert as_of == latest and study_end == old
        (output_dir / "report.md").write_text("fresh publication", encoding="utf-8")

    monkeypatch.setattr(pipeline, "expected_market_session", lambda requested, now: requested)
    monkeypatch.setattr(pipeline, "install_request_timeout", lambda: None)
    monkeypatch.setattr(pipeline, "fetch_universe", fetch)
    monkeypatch.setattr(pipeline, "build_weekly_flows", lambda *args: pd.DataFrame({"x": [1]}))
    monkeypatch.setattr(pipeline, "analyze_candidates", candidate_inputs)
    monkeypatch.setattr(pipeline, "run_backtest", historical_inputs)
    monkeypatch.setattr(pipeline, "make_recommendations", lambda *args: pd.DataFrame())
    monkeypatch.setattr(pipeline, "write_outputs", write)
    monkeypatch.setattr(sys, "argv", ["cloud_pipeline", "--config", str(config), "--daily", "--as-of", str(latest.date())])

    current = {"600001"}  # One ticker reports the new date; Shenzhen does not.
    assert pipeline.main() == 2
    assert previous.read_text(encoding="utf-8") == "previous publication"

    current.update(["000001", "000002", "000003", "000004"])
    assert pipeline.main() == 0
    assert previous.read_text(encoding="utf-8") == "fresh publication"
