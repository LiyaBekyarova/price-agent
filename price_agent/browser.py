"""Actuators: the agent acts on the web by opening pages.

PlaywrightBrowser drives a real Chromium (handles JavaScript-heavy shops).
HttpBrowser is a light fallback that just downloads HTML.
Both save every page in a cache folder, so experiments can be repeated
offline on exactly the same pages (deterministic mode).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (student project; price comparison agent)",
           "Accept-Language": "bg-BG,bg;q=0.9,en;q=0.8"}


class PageCache:
    def __init__(self, folder: str = ".cache", mode: str = "use"):
        # mode: "use" = read cache if present, "off" = always download, "only" = offline
        self.folder, self.mode = Path(folder), mode
        self.folder.mkdir(exist_ok=True)

    def _path(self, url: str) -> Path:
        return self.folder / (hashlib.sha1(url.encode()).hexdigest() + ".html")

    def get(self, url: str) -> str | None:
        p = self._path(url)
        return p.read_text(encoding="utf-8") if self.mode != "off" and p.exists() else None

    def put(self, url: str, html: str) -> None:
        self._path(url).write_text(html, encoding="utf-8")


BOT_CHECK = ("Един момент...", "Just a moment...", "Проверка за сигурност", "cf-challenge", "challenge-platform")


def is_bot_check(html: str) -> bool:
    return len(html) < 100_000 and any(mark in html for mark in BOT_CHECK)


class BaseBrowser:
    def __init__(self, cache: PageCache, delay: float = 1.0):
        self.cache, self.delay = cache, delay   # delay = politeness pause between requests

    def open(self, url: str) -> str | None:
        if (html := self.cache.get(url)) is not None:
            return None if is_bot_check(html) else html
        if self.cache.mode == "only":
            return None
        html = self._download(url)
        if html and is_bot_check(html):
            return None
        if html:
            self.cache.put(url, html)
            time.sleep(self.delay)
        return html

    def _download(self, url: str) -> str | None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class HttpBrowser(BaseBrowser):
    def _download(self, url: str) -> str | None:
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            if not r.ok:
                return None
            if "charset" not in r.headers.get("content-type", "").lower():
                r.encoding = "utf-8"          # Bulgarian pages: avoid mojibake
            return r.text
        except requests.RequestException:
            return None


class PlaywrightBrowser(BaseBrowser):
    def __init__(self, cache: PageCache, delay: float = 1.0, headless: bool = True):
        super().__init__(cache, delay)
        from playwright.sync_api import sync_playwright
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(headless=headless)
        self._page = self._browser.new_page(user_agent=HEADERS["User-Agent"],
                                            locale="bg-BG")

    def _download(self, url: str) -> str | None:
        try:
            self._page.goto(url, wait_until="domcontentloaded", timeout=30000)
            self._page.wait_for_timeout(1500)          # let JS render product lists
            self._page.mouse.wheel(0, 4000)            # scroll to load lazy items
            self._page.wait_for_timeout(500)
            return self._page.content()
        except Exception:
            return None

    def close(self) -> None:
        self._browser.close()
        self._pw.stop()


def make_browser(kind: str, cache: PageCache, delay: float, headless: bool = True) -> BaseBrowser:
    if kind == "playwright":
        try:
            return PlaywrightBrowser(cache, delay, headless)
        except Exception as e:  # browser binaries missing etc.
            print(f"[browser] Playwright unavailable ({e}); using plain HTTP.")
    return HttpBrowser(cache, delay)
