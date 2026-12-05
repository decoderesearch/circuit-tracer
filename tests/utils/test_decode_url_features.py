"""decode_url_features must decode each query value once, after the query string is split.

Neuronpedia graph URLs carry JSON in query parameters encoded like the browser's
URLSearchParams: spaces as '+', and '&', '#', '+' and '%' inside values percent-escaped.
"""

import json
from urllib.parse import urlencode

from circuit_tracer.utils.decode_url_features import Feature, decode_url_features


def _url(**params) -> str:
    return "https://www.neuronpedia.org/gemma-2-2b/graph?" + urlencode(params)


def test_plain_supernodes_and_pinned_ids():
    url = _url(
        slug="g",
        supernodes=json.dumps([["say Austin", "21_5943_10", "7_691_10"]]),
        pinnedIds="27_708_5,E_12978_2",
    )
    supernodes, singletons = decode_url_features(url)
    assert supernodes == {"say Austin": [Feature(21, 10, 5943), Feature(7, 10, 691)]}
    assert singletons == [Feature(27, 5, 708), Feature(-1, 2, 12978)]


def test_ampersand_in_supernode_name():
    url = _url(slug="g", supernodes=json.dumps([["Texas & capitals", "21_5943_10"]]))
    supernodes, _ = decode_url_features(url)
    assert supernodes == {"Texas & capitals": [Feature(21, 10, 5943)]}


def test_plus_in_supernode_name():
    url = _url(slug="g", supernodes=json.dumps([["C++ code", "21_5943_10"]]))
    supernodes, _ = decode_url_features(url)
    assert list(supernodes) == ["C++ code"]


def test_hash_in_an_earlier_parameter_does_not_drop_later_ones():
    url = _url(
        slug="g",
        clerps=json.dumps([["2413277", "#1 ranked"]]),
        pinnedIds="27_708_5",
        supernodes=json.dumps([["say Austin", "21_5943_10"]]),
    )
    supernodes, singletons = decode_url_features(url)
    assert supernodes == {"say Austin": [Feature(21, 10, 5943)]}
    assert singletons == [Feature(27, 5, 708)]


def test_tutorial_url_still_decodes():
    # Copied from demos/circuit_tracing_tutorial.ipynb (single-encoded, '+' for spaces).
    url = (
        "https://www.neuronpedia.org/gemma-2-2b/graph?slug=gemma-fact-dallas-austin"
        "&supernodes=%5B%5B%22capital%22%2C%2215_4494_4%22%2C%226_4662_4%22%5D%2C"
        "%5B%22capital+cities+%2F+say+a+capital+city%22%2C%2221_5943_10%22%5D%5D"
        "&pinnedIds=27_22605_10%2CE_26865_9"
    )
    supernodes, singletons = decode_url_features(url)
    assert supernodes == {
        "capital": [Feature(15, 4, 4494), Feature(6, 4, 4662)],
        "capital cities / say a capital city": [Feature(21, 10, 5943)],
    }
    assert singletons == [Feature(27, 10, 22605), Feature(-1, 9, 26865)]
