"""联网搜索工具。

优先请求 Bing 的 RSS 输出（结构稳定，不用解析页面），没有结果时回退到
Bing HTML 页面解析。只依赖标准库，不引入额外的 HTTP 客户端。

工具内部处理网络和业务错误，统一由 ToolManager 转换为工具消息。
"""

import html
import re
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from langchain_core.tools import tool


SEARCH_ENDPOINT = "https://www.bing.com/search"
# 单次 HTTP 请求的上限。工具整体预算由注册时的 timeout_seconds 兜底，
# 必须比这里大：RSS 没结果时还会再请求一次 HTML。
REQUEST_TIMEOUT_SECONDS = 8
DEFAULT_MAX_RESULTS = 5
MAX_RESULTS_LIMIT = 10
SNIPPET_MAX_CHARS = 160
QUERY_MAX_CHARS = 200

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_SNIPPET_RE = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
_ANCHOR_RE = re.compile(
    r'<h2[^>]*>\s*<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.S,
)


def _clean_text(raw) -> str:
    """去掉标签、反转义实体、压缩空白。"""
    if not raw:
        return ""
    text = _TAG_RE.sub(" ", str(raw))
    text = html.unescape(text)
    return _SPACE_RE.sub(" ", text).strip()


def _truncate(text: str, limit: int = SNIPPET_MAX_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def _fetch(url: str, timeout: float = REQUEST_TIMEOUT_SECONDS) -> str:
    """请求页面并按响应头解码；超时和网络故障分开上报。"""
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": _USER_AGENT,
            "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            # 不协商压缩，省掉解压逻辑。
            "Accept-Encoding": "identity",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code == 429 or exc.code >= 500:
            raise ConnectionError(
                f"搜索服务暂时不可用（HTTP {exc.code}）"
            ) from exc
        raise ValueError(
            f"搜索请求被拒绝（HTTP {exc.code}），请稍后重试或更换关键词"
        ) from exc
    except (urllib.error.URLError, OSError) as exc:
        # urlopen 会把 socket 超时包成 URLError，真正的异常在 reason 里。
        if isinstance(getattr(exc, "reason", exc), TimeoutError):
            raise TimeoutError(
                f"搜索请求超时（超过 {timeout:g} 秒）"
            ) from exc
        raise ConnectionError(f"搜索服务连接失败：{exc}") from exc


def _parse_rss(payload: str) -> list[dict]:
    """解析 Bing RSS，返回 [{title, url, snippet}]。"""
    try:
        root = ET.fromstring(payload)
    except ET.ParseError:
        return []

    results = []
    for item in root.findall("./channel/item"):
        title = _clean_text(item.findtext("title"))
        url = (item.findtext("link") or "").strip()
        if not title or not url:
            continue
        results.append(
            {
                "title": title,
                "url": url,
                "snippet": _clean_text(item.findtext("description")),
            }
        )
    return results


def _parse_html(page: str) -> list[dict]:
    """回退路径：按 Bing 结果卡片切块，取标题、链接和摘要。"""
    results = []
    for block in page.split('<li class="b_algo"')[1:]:
        anchor = _ANCHOR_RE.search(block)
        if not anchor:
            continue
        snippet_match = _SNIPPET_RE.search(block)
        results.append(
            {
                "title": _clean_text(anchor.group(2)),
                "url": anchor.group(1).strip(),
                "snippet": _clean_text(
                    snippet_match.group(1) if snippet_match else ""
                ),
            }
        )
    return results


def _format_results(query: str, results: list[dict]) -> str:
    if not results:
        return (
            f"没有找到与「{query}」相关的搜索结果。"
            "可以尝试更换关键词、减少限定词，或使用更通用的描述。"
        )

    lines = [f"「{query}」的搜索结果（{len(results)} 条）："]
    for index, item in enumerate(results, start=1):
        snippet = _truncate(item["snippet"]) or "（无摘要）"
        lines.append(
            f"{index}. {item['title']}\n"
            f"   链接：{item['url']}\n"
            f"   摘要：{snippet}"
        )
    lines.append("以上结果来自公开搜索引擎，正文未抓取，引用前请核对原文。")
    return "\n".join(lines)


@tool(
    description=(
        "联网搜索公开网页。适用于最新新闻、实时数据，以及你不确定或可能过时的信息。"
        "输入简洁的搜索关键词，返回标题、链接和摘要，不抓取网页正文。"
    )
)
def web_search(query: str, max_results: int = DEFAULT_MAX_RESULTS) -> str:
    """使用 Bing 搜索公开网页，返回标题、链接与摘要。"""
    query = (query or "").strip()
    if not query:
        raise ValueError("搜索关键词不能为空")
    if len(query) > QUERY_MAX_CHARS:
        raise ValueError(
            f"搜索关键词过长，请精简到 {QUERY_MAX_CHARS} 字以内"
        )

    try:
        limit = int(max_results)
    except (TypeError, ValueError):
        limit = DEFAULT_MAX_RESULTS
    limit = max(1, min(limit, MAX_RESULTS_LIMIT))

    quoted = urllib.parse.quote_plus(query)
    rss_url = (
        f"{SEARCH_ENDPOINT}?format=rss&q={quoted}"
        f"&count={limit}&setlang=zh-CN"
    )
    results = _parse_rss(_fetch(rss_url))

    if not results:
        html_url = (
            f"{SEARCH_ENDPOINT}?q={quoted}"
            f"&count={limit}&setlang=zh-CN"
        )
        results = _parse_html(_fetch(html_url))

    return _format_results(query, results[:limit])
