"""Live Web Search Fallback for Real-Time Vietnamese Hardware Prices & Unknown Specs."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import html
from html.parser import HTMLParser
import re
import threading
import time
from typing import Iterable
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    url: str
    snippet: str
    domain: str


def _clean_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _decode_ddg_href(raw_href: str) -> str:
    href = html.unescape((raw_href or "").strip())
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urllib.parse.urlparse(href)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg", [])
        if uddg:
            href = urllib.parse.unquote(uddg[0])
    if href.startswith(("http://", "https://")) and "duckduckgo.com/y.js" not in href:
        return href
    return ""


class _DuckDuckGoHTMLParser(HTMLParser):
    """Lightweight stdlib parser for DuckDuckGo HTML search results."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.results: list[WebSearchResult] = []
        self._in_title_a = False
        self._in_snippet = False
        self._cur_href = ""
        self._cur_title: list[str] = []
        self._cur_snippet: list[str] = []

    def _flush_pending(self) -> None:
        title = _clean_text("".join(self._cur_title))
        url = _decode_ddg_href(self._cur_href)
        snippet = _clean_text("".join(self._cur_snippet))
        if title and url:
            dom = urllib.parse.urlparse(url).netloc.lower().lstrip("www.")
            self.results.append(WebSearchResult(title=title, url=url, snippet=snippet, domain=dom))
        self._cur_href = ""
        self._cur_title = []
        self._cur_snippet = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k: (v or "") for k, v in attrs}
        cls = attr_map.get("class", "")
        if tag == "a" and ("result__a" in cls or "result-link" in cls):
            self._flush_pending()
            self._in_title_a = True
            self._cur_href = attr_map.get("href", "")
            self._cur_title = []
        elif ("result__snippet" in cls or "result-snippet" in cls) and tag in ("a", "div", "td", "span"):
            self._in_snippet = True
            self._cur_snippet = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_a:
            self._in_title_a = False
        elif self._in_snippet and tag in ("a", "div", "td", "span"):
            self._in_snippet = False
            self._flush_pending()

    def handle_data(self, data: str) -> None:
        if self._in_title_a:
            self._cur_title.append(data)
        elif self._in_snippet:
            self._cur_snippet.append(data)

    def handle_entityref(self, name: str) -> None:
        self.handle_data(f"&{name};")

    def handle_charref(self, name: str) -> None:
        self.handle_data(f"&#{name};")

    def close(self) -> None:
        super().close()
        self._flush_pending()


class LiveWebSearcher:
    """Queries DuckDuckGo HTML/Lite & Bing RSS with RAM-only TTL LRU cache & circuit breaker."""

    _ENDPOINTS = (
        "https://html.duckduckgo.com/html/",
        "https://lite.duckduckgo.com/lite/",
    )

    def __init__(
        self,
        timeout_s: float = 5.0,
        max_results: int = 4,
        cache_ttl_s: float = 600.0,
        max_cache_entries: int = 128,
    ) -> None:
        self.timeout_s = float(timeout_s)
        self.max_results = int(max_results)
        self.cache_ttl_s = float(cache_ttl_s)
        self.max_cache_entries = int(max_cache_entries)
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, tuple[float, list[WebSearchResult]]] = OrderedDict()
        self._consecutive_failures = 0
        self._circuit_open_until = 0.0

    def clear_cache(self) -> None:
        """Clears RAM-only search cache on server shutdown."""
        with self._lock:
            self._cache.clear()
            self._consecutive_failures = 0
            self._circuit_open_until = 0.0

    def _fetch_endpoint(self, endpoint: str, query: str) -> list[WebSearchResult]:
        payload = urllib.parse.urlencode({"q": query, "kl": "vn-vi"}).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
                "Referer": "https://duckduckgo.com/",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if status not in (200, 201):
                return []
            raw_html = resp.read().decode("utf-8", errors="replace")
        # Refuse / never bypass anti-bot challenge pages
        low_html = raw_html.lower()
        if "anomaly.js" in low_html or "g-recaptcha" in low_html or "cf-turnstile" in low_html:
            return []
        parser = _DuckDuckGoHTMLParser()
        parser.feed(raw_html)
        parser.close()
        dedup: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in parser.results:
            if item.url in seen_urls:
                continue
            seen_urls.add(item.url)
            dedup.append(item)
            if len(dedup) >= self.max_results:
                break
        return dedup

    def _fetch_bing_rss(self, query: str, limit: int) -> list[WebSearchResult]:
        """Lightweight RSS search fallback if DuckDuckGo HTML/Lite is rate-limited."""
        qs = urllib.parse.urlencode({"q": query, "format": "rss", "setlang": "vi-VN"})
        req = urllib.request.Request(
            f"https://www.bing.com/search?{qs}",
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
                ),
                "Accept-Language": "vi-VN,vi;q=0.9,en;q=0.8",
            },
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            status = getattr(resp, "status", 200)
            if status not in (200, 201):
                return []
            raw_xml = resp.read().decode("utf-8", errors="replace")
        if "<rss" not in raw_xml.lower():
            return []
        root = ET.fromstring(raw_xml)
        off_topic_news = ("gia vang", "giá vàng", "ty gia", "tỷ giá", "chung khoan", "xo so", "vietlott")
        hw_re = re.compile(
            r"\b(?:rtx|gtx|rx|arc|gpu|vga|cpu|ryzen|intel|core|ram|ddr4|ddr5|ssd|nvme|mainboard|psu|gearvn|hacom|phongvu|nguyencong|cellphones|anphat|tinhocngoisao|nvidia|amd)\b",
            re.IGNORECASE,
        )
        q_tokens = [
            t
            for t in re.findall(r"[a-z0-9]{3,}", query.lower())
            if t not in ("gia", "ban", "viet", "nam", "2026", "thong", "thuat", "phan", "cung", "bao", "nhieu", "hom", "nay", "thuc")
        ]
        out: list[WebSearchResult] = []
        seen_urls: set[str] = set()
        for item in root.findall("./channel/item"):
            title = _clean_text(item.findtext("title", ""))
            url = (item.findtext("link", "") or "").strip()
            snippet = _clean_text(item.findtext("description", ""))
            blob = f"{title} {snippet} {url}".lower()
            if any(bad in blob for bad in off_topic_news):
                continue
            is_relevant = bool(hw_re.search(blob)) or any(re.search(rf"\b{re.escape(qt)}\b", blob) for qt in q_tokens)
            if is_relevant and title and url.startswith(("http://", "https://")) and url not in seen_urls:
                seen_urls.add(url)
                dom = urllib.parse.urlparse(url).netloc.lower().lstrip("www.")
                out.append(WebSearchResult(title=title, url=url, snippet=snippet, domain=dom))
                if len(out) >= limit:
                    break
        return out

    def search(self, query: str, max_results: int | None = None) -> list[WebSearchResult]:
        q = (query or "").strip()
        if not q:
            return []
        limit = max_results if max_results is not None else self.max_results
        cache_key = f"{q.lower()}|{limit}"
        now = time.monotonic()

        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                ts, items = cached
                if now - ts <= self.cache_ttl_s:
                    self._cache.move_to_end(cache_key)
                    return list(items[:limit])
                self._cache.pop(cache_key, None)
            if now < self._circuit_open_until:
                return []

        found_hits: list[WebSearchResult] = []
        network_failed_all = True
        for ep in self._ENDPOINTS:
            try:
                hits = self._fetch_endpoint(ep, q)
                network_failed_all = False
                if hits:
                    found_hits = hits[:limit]
                    break
            except Exception:
                continue
        if not found_hits:
            try:
                hits = self._fetch_bing_rss(q, limit)
                network_failed_all = False
                if hits:
                    found_hits = hits[:limit]
            except Exception:
                pass

        with self._lock:
            if found_hits:
                self._consecutive_failures = 0
                self._circuit_open_until = 0.0
                self._cache[cache_key] = (now, list(found_hits))
                while len(self._cache) > self.max_cache_entries:
                    self._cache.popitem(last=False)
                return list(found_hits)
            if network_failed_all:
                self._consecutive_failures += 1
                if self._consecutive_failures >= 3:
                    self._circuit_open_until = now + 20.0
            else:
                self._consecutive_failures = 0
                self._cache[cache_key] = (now, [])
                while len(self._cache) > self.max_cache_entries:
                    self._cache.popitem(last=False)
        return []

    def search_hardware_vietnam(
        self,
        query: str,
        price_focus: bool = False,
        max_results: int | None = None,
    ) -> list[WebSearchResult]:
        q = (query or "").strip()
        if not q:
            return []
        if price_focus:
            refined = f"giá bán {q} Việt Nam GearVN HACOM Phong Vũ 2026"
        else:
            refined = f"{q} thông số kỹ thuật phần cứng PC"
        hits = self.search(refined, max_results=max_results)
        if not hits and refined != q:
            hits = self.search(q, max_results=max_results)
        return hits

    @staticmethod
    def format_results_markdown(
        results: Iterable[WebSearchResult],
        header: str = "### Kết quả tra cứu trực tiếp trên Internet",
    ) -> str:
        items = list(results)
        if not items:
            return ""
        lines = [header]
        for idx, item in enumerate(items, start=1):
            safe_title = item.title.replace("[", "(").replace("]", ")")
            snippet = item.snippet or "Xem chi tiết thông số & giá niêm yết tại trang nguồn."
            lines.append(
                f"{idx}. **[{safe_title}]({item.url})** (`{item.domain}`)\n   {snippet}"
            )
        return "\n".join(lines)
