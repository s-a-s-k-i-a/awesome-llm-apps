"""Exercise both cloud (Gemini) and local (Ollama) property analysis stacks offline."""

import os
from types import SimpleNamespace
from unittest.mock import patch

from agno.models.google import Gemini
from agno.models.ollama import Ollama
from agno.run.base import RunStatus
import pytest

import ai_real_estate_agent_team as cloud
import local_ai_real_estate_agent_team as local
import real_estate_core as core


def test_model_defaults_and_overrides():
    with patch.dict(os.environ, {}, clear=True):
        assert cloud.get_gemini_model() == "gemini-helium"
        assert local.get_ollama_model() == "gpt-oss:20b"
    with patch.dict(os.environ, {"GEMINI_MODEL": "   ", "OLLAMA_MODEL": "  "}, clear=True):
        assert cloud.get_gemini_model() == "gemini-helium"
        assert local.get_ollama_model() == "gpt-oss:20b"
    with patch.dict(
        os.environ,
        {"GEMINI_MODEL": " gemini-4-neon ", "OLLAMA_MODEL": " qwen3:14b "},
        clear=True,
    ):
        assert cloud.get_gemini_model() == "gemini-4-neon"
        assert local.get_ollama_model() == "qwen3:14b"


@pytest.mark.parametrize("app, expected_model", [(cloud, Gemini), (local, Ollama)])
def test_property_analysis(app, expected_model):
    model = app.build_model("offline-key") if app is cloud else app.build_model()
    assert isinstance(model, expected_model)

    listing = {"address": "1 Example Lane", "price": "$200,000"}
    fake_firecrawl = app.FirecrawlApp(api_key="fc-offline")
    kwargs = {"google_api_key": "offline-key"} if app is cloud else {}

    with (
        patch.object(app, "FirecrawlApp", return_value=fake_firecrawl),
        patch.object(
            fake_firecrawl,
            "extract",
            autospec=True,
            return_value=SimpleNamespace(success=True, data={"properties": [listing]}),
        ),
        patch.object(
            core.Agent,
            "run",
            side_effect=[
                SimpleNamespace(status=RunStatus.completed, content="Market summary"),
                SimpleNamespace(status=RunStatus.completed, content="Valuation"),
            ],
        ) as run_mock,
    ):
        report = app.run_sequential_analysis(
            city="Austin",
            state="TX",
            user_criteria={},
            selected_websites=["Zillow"],
            firecrawl_api_key="fc-offline",
            update_callback=lambda *args: None,
            **kwargs,
        )

    assert report["properties"] == [listing]
    assert report["market_analysis"] == "Market summary"
    assert report["property_valuations"] == "Valuation"
    assert "1 Example Lane" in run_mock.call_args_list[0].args[0]


def test_average_price_parses_abbreviated_and_formatted_currencies():
    assert core._average_price([{"price": "$1.2M"}]) == "$1,200,000"
    assert core._average_price([{"price": "$750K"}]) == "$750,000"
    assert core._average_price([{"price": "$1,200,000"}, {"price": "$800K"}]) == "$1,000,000"
    assert core._average_price([{"price": "Price not available"}]) == "N/A"


def test_average_price_with_written_units():
    assert core._parse_price("$800 thousand") == 800_000
    assert core._parse_price("$1,250 thousand") == 1_250_000
    assert core._parse_price("$1.2 million USD") == 1_200_000
    assert core._parse_price("$1.25 BILLION") == 1_250_000_000
    assert core._average_price([{"price": "$1.2 million"}, {"price": "$800K"}]) == "$1,000,000"


def test_average_price_keeps_place_names_out_of_the_amount():
    prices = ["$650,000 Thousand Oaks", "$1,200,000 Thousand Oaks"]
    assert [core._parse_price(price) for price in prices] == [650_000, 1_200_000]
    assert core._parse_price("$725,000 Million Dollar Way") == 725_000
    assert core._average_price([{"price": price} for price in prices]) == "$925,000"


def test_search_urls_stay_well_formed_without_state():
    urls = core._build_search_urls("Austin", "", list(core.WEBSITES))
    assert urls == [
        "https://www.zillow.com/homes/for_sale/austin/",
        "https://www.realtor.com/realestateandhomes-search/austin/pg-1",
        "https://www.trulia.com/for_sale/Austin/",
        "https://www.homes.com/homes-for-sale/austin/",
    ]


def test_failed_agent_run_raises_clear_error():
    listing = {"address": "1 Example Lane", "price": "$200,000"}
    fake_firecrawl = cloud.FirecrawlApp(api_key="fc-offline")

    with (
        patch.object(cloud, "FirecrawlApp", return_value=fake_firecrawl),
        patch.object(
            fake_firecrawl,
            "extract",
            autospec=True,
            return_value=SimpleNamespace(success=True, data={"properties": [listing]}),
        ),
        patch.object(
            core.Agent,
            "run",
            return_value=SimpleNamespace(status=RunStatus.error, content="quota exceeded"),
        ),
        pytest.raises(RuntimeError, match="quota exceeded"),
    ):
        cloud.run_sequential_analysis(
            city="Austin",
            state="TX",
            user_criteria={},
            selected_websites=["Zillow"],
            firecrawl_api_key="fc-offline",
            google_api_key="offline-key",
            update_callback=lambda *args: None,
        )
