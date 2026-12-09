from __future__ import annotations

import pytest

from backend.pipeline.ingest import parse_repo_url


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://github.com/psf/requests", ("psf", "requests")),
        ("https://github.com/psf/requests.git", ("psf", "requests")),
        ("https://github.com/psf/requests/", ("psf", "requests")),
        ("https://github.com/psf/requests.git/", ("psf", "requests")),
        ("https://github.com/scikit-learn/scikit-learn", ("scikit-learn", "scikit-learn")),
        ("https://github.com/my_org.1/repo-2.0", ("my_org.1", "repo-2.0")),
    ],
)
def test_parse_repo_url_valid(url: str, expected: tuple[str, str]) -> None:
    """Accept canonical GitHub HTTPS repo URLs with optional .git and trailing slash."""
    assert parse_repo_url(url) == expected


@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://github.com/psf/requests",
        "https://gitlab.com/psf/requests",
        "https://github.com/psf",
        "https://github.com/psf/requests/issues",
        "https://github.com/psf/requests/tree/main",
        " https://github.com/psf/requests",
        "https://github.com/psf/requests ",
        "https://github.com/psf/requests\n",
        "https://github.com/psf/re quests",
        "https://github.com/a/b; rm -rf /",
        "https://github.com/a/b$(whoami)",
        "https://github.com/a/b&&calc",
        "https://github.com/a/.",
        "https://github.com/../b",
        "https://github.com/a/.git",
    ],
)
def test_parse_repo_url_invalid(url: str) -> None:
    """Reject non-GitHub hosts, extra path segments, whitespace, and shell injection."""
    with pytest.raises(ValueError):
        parse_repo_url(url)
