import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from bs4 import BeautifulSoup

TRACKING_PARAMS_PREFIXES = ("utm_", "mc_", "oly_")
TRACKING_PARAMS_EXACT = {"ref", "source", "fbclid", "gclid", "igshid", "yclid", "spm"}
NOISE_TAGS = ("script", "style", "nav", "header", "footer", "aside", "noscript", "iframe", "form")


def normalize_url(url: str) -> str:
    """Strip tracking parameters, fragments, and normalize scheme/host/trailing slash."""
    if not url:
        return ""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]

    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(TRACKING_PARAMS_PREFIXES)
        and k.lower() not in TRACKING_PARAMS_EXACT
    ]
    query = urlencode(sorted(filtered_query))
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", query, ""))


def clean_html_text(raw_html: str) -> str:
    """Strip HTML tags, navbars, scripts, and ads, returning normalized plain text."""
    if not raw_html:
        return ""
    soup = BeautifulSoup(raw_html, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()

    # Remove common ad/promo containers by class or id
    for el in soup.find_all(attrs={"class": re.compile(r"(ad-|ads|promo|newsletter|sidebar|cookie)", re.I)}):
        el.decompose()

    text = soup.get_text(separator=" ")
    return re.sub(r"\s+", " ", text).strip()
