"""
Font input pipeline.

输入文件 input.xlsx 中全部为「字体」，与软件包(npm/pypi/maven...)的处理逻辑不同：
- 字体来源站点高度分散（Google Fonts、猫啃网、Fontshare、微信公众号、站酷……），
  大部分没有标准化 API，需要「针对性爬虫 + 小片段 LLM 抽取」来获取授权(license)与版权(copyright)信息。
- 能复用的能力尽量复用：来源是 github.com 的字体直接走既有 GitHub 流程；
  Google Fonts 复用 GitHub API client 读 google/fonts 仓库。

核心约束：**绝不把整页 HTML 丢给 LLM**。每个站点适配器先把页面裁剪到「授权/版权/作者」
相关的小片段（默认上限 _SNIPPET_CHAR_LIMIT 字符），再交给 LLM 归一化。
Google Fonts 的许可标识沿用目录与元数据映射，版权单独使用通用 LLM 提取。

每个 handler 返回与软件包流程一致的结果字段（见 RESULT_COLUMNS_ORDER），
以便复用 main.py 中既有的输出/风险评级/列重排逻辑。
"""

import ast
import re
import json
import asyncio
import logging
from typing import Optional, Dict, Any, List
from urllib.parse import urlparse, unquote

import httpx
from bs4 import BeautifulSoup
from .font_copyright import embedded_notice, font_notice, github_fonts, page_fonts

logger = logging.getLogger("font")

# ---------------------------------------------------------------------------
# 通用配置
# ---------------------------------------------------------------------------
_UA = {"User-Agent": "Mozilla/5.0 (compatible; FontLicenseBot/1.0)"}
_HTTP_TIMEOUT = 20.0
# 交给 LLM 的片段字符上限（控制 token 成本，绝不传整页）
_SNIPPET_CHAR_LIMIT = 1800
# 抽取片段时围绕关键词的上下文窗口（字符）
_KEYWORD_WINDOW = 220

# 授权/版权相关关键词（中英文），用于在正文中定位相关片段
_LICENSE_KEYWORDS = [
    "授权", "版权", "著作权", "商用", "商业", "免费", "可商用", "可免费", "禁止",
    "字体来源", "字体作者", "设计师", "版权说明", "使用许可", "协议",
    "license", "licence", "copyright", "©", "commercial", "free for",
    "open font", "ofl", "apache", "all rights reserved",
]

# ---------------------------------------------------------------------------
# 站点分类（用于路由 + 统计）
# ---------------------------------------------------------------------------
# category 说明：
#   github        -> 复用既有 GitHub 流程（process_github_repository）
#   google_fonts  -> 复用 GitHub API client 读 google/fonts 仓库（按真实 LICENSE 判定）
#   fontshare     -> Indian Type Foundry，统一 ITF Free Font License（规则判定，无需 LLM）
#   maoken        -> 猫啃网聚合站，结构化页面，定向片段抽取
#   crawl_llm     -> 长尾分散站点，通用爬虫 + 小片段 LLM 抽取
GITHUB_DOMAINS = {"github.com"}
GOOGLE_FONTS_DOMAINS = {"fonts.google.com"}
FONTSHARE_DOMAINS = {"www.fontshare.com", "fontshare.com"}
MAOKEN_DOMAINS = {"www.maoken.com", "maoken.com"}


def classify_font_source(url: str) -> str:
    """根据 URL 域名返回处理类别。"""
    domain = urlparse(str(url)).netloc.lower()
    if domain in GITHUB_DOMAINS:
        return "google_fonts" if _gf_github_path(url) else "github"
    if domain in GOOGLE_FONTS_DOMAINS:
        return "google_fonts"
    if domain in FONTSHARE_DOMAINS:
        return "fontshare"
    if domain in MAOKEN_DOMAINS:
        return "maoken"
    return "crawl_llm"


# ---------------------------------------------------------------------------
# 结果构造
# ---------------------------------------------------------------------------
def _make_result(
    *,
    name, version, url,
    repo_url=None,
    license_type=None,
    license_file_license=None,
    copyright_notice=None,
    license_files=None,
    reason=None,
    source=None,
    status="success",
    error=None,
) -> Dict[str, Any]:
    """构造与软件包流程一致的结果字段。"""
    return {
        "input_url": url,
        "input_name": name,
        "input_version": version,
        "component_name": name,
        "repo_url": repo_url,
        "license_type": license_type,
        "license_file_license": license_file_license,
        "readme_license": None,
        "copyright_notice": copyright_notice,
        "license_files": license_files,
        "license_analysis": {
            "license_determination_reason": reason,
            "license_source": source,
        },
        "has_license_conflict": False,
        "status": status,
        "error": error,
    }


def _pending_result(name, version, url, category) -> Dict[str, Any]:
    return _make_result(
        name=name, version=version, url=url,
        status="pending_font_adapter",
        error=f"字体来源 [{category}] 的适配器尚未实现（域名: {urlparse(str(url)).netloc}）",
    )


# ---------------------------------------------------------------------------
# 通用爬取 / 片段抽取工具
# ---------------------------------------------------------------------------
async def _fetch_html(url: str) -> Optional[str]:
    """抓取页面 HTML，失败返回 None。"""
    try:
        async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT, follow_redirects=True, headers=_UA) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.text
    except Exception as e:
        logger.warning(f"抓取失败 {url}: {type(e).__name__} {e}")
        return None


def _html_to_text(html) -> str:
    """提取正文纯文本（去脚本/样式），允许同一份 DOM 按授权和版权分别取证。"""
    soup = html if isinstance(html, BeautifulSoup) else BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    text = soup.get_text("\n")
    # 压缩空行
    lines = [ln.strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def extract_license_snippet(text: str, char_limit: int = _SNIPPET_CHAR_LIMIT) -> str:
    """在正文中围绕授权/版权关键词截取片段，控制送入 LLM 的体量。

    若未命中关键词，则回退取正文开头若干字符（仍受 char_limit 限制）。
    """
    if not text:
        return ""
    lowered = text.lower()
    spans: List[tuple] = []
    for kw in _LICENSE_KEYWORDS:
        start = 0
        kw_l = kw.lower()
        while True:
            idx = lowered.find(kw_l, start)
            if idx == -1:
                break
            spans.append((max(0, idx - _KEYWORD_WINDOW), min(len(text), idx + len(kw) + _KEYWORD_WINDOW)))
            start = idx + len(kw)
            if len(spans) > 60:
                break

    if not spans:
        return text[:char_limit]

    # 合并重叠区间
    spans.sort()
    merged = [spans[0]]
    for s, e in spans[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    out: List[str] = []
    total = 0
    for s, e in merged:
        chunk = text[s:e]
        if total + len(chunk) > char_limit:
            chunk = chunk[: char_limit - total]
        out.append(chunk)
        total += len(chunk)
        if total >= char_limit:
            break
    return "\n...\n".join(out)


# Keep the existing license prompt stable. Its author field is not a verified notice.
_LLM_PROMPT = """你是字体授权信息抽取助手。下面是从某个字体页面截取的片段（不是完整页面）。
请只依据片段内容，判断该字体的授权情况，并输出**严格的 JSON**，不要任何额外文字：

非标许可与自定义 SPDX 标识规则：
1. 能确认属于 SPDX License List 已收录许可的，使用其官方标识。商业限制或非开源属性本身不构成使用自定义标识的理由。
2. 原文明示且格式有效的 LicenseRef- 标识应原样保留；格式不符时在 reason 中说明，不擅自映射成其他许可。
3. 原文明确提供未收录的自定义许可名称或实际授权条款时，license_type 使用 LicenseRef-<许可英文简称>[-<版本>]。简称依据原文许可名称或发布方生成；版本仅在原文明示时添加，不虚构名称、发布方或版本。
4. 固定使用 LicenseRef- 前缀，后缀非空且仅含 ASCII 英文字母、数字、半角连字符和点号，不含空格、中文、下划线或斜杠。
5. 不因文本相似，就把带有额外限制或实质修改的协议归为 MIT、BSD、Apache 等标准许可。
6. 缺少或无法确认许可证据时，沿用现有“未知”规则，不生成 LicenseRef-Unknown 等标识掩盖证据缺失。
7. 不将“商用免费”“个人非商用”“自定义许可”等描述直接作为 SPDX 标识；授权性质写入 commercial_use，限制、原文依据和命名依据写入 reason。
8. 自定义标识适用现有许可关系规则；保持现有 JSON 字段，不增加新的输出字段。

{{
  "license_type": "授权类型，如 OFL-1.1 / Apache-2.0 / SIL OFL / 商用免费 / 个人非商用 / 未知",
  "copyright_notice": "版权/作者信息，没有则填 null",
  "commercial_use": "allowed / not_allowed / unknown",
  "reason": "判断依据，一句话中文"
}}

字体名称：{name}
来源 URL：{url}
页面片段：
\"\"\"
{snippet}
\"\"\"
"""


async def _llm_extract_license(name, url, snippet: str) -> Dict[str, Any]:
    """用小片段调用 LLM 抽取授权信息，返回 dict。"""
    from core.llm_provider import generate_text_async
    prompt = _LLM_PROMPT.format(name=name, url=url, snippet=snippet)
    raw = await generate_text_async(prompt)
    # 去掉可能的 ```json 包裹
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        # 容错：尝试截取第一个 {...}
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
        logger.warning(f"LLM 返回无法解析为 JSON: {raw[:200]}")
        return {"license_type": "未知", "copyright_notice": None, "commercial_use": "unknown", "reason": "LLM 输出解析失败"}


# ---------------------------------------------------------------------------
# Google Fonts 适配器（复用 GitHub API client 读 google/fonts 仓库）
# ---------------------------------------------------------------------------
# google/fonts 顶层目录即授权类型；不假定 OFL，按真实命中目录 + LICENSE 文件判定
_GF_LICENSE_DIRS = ["ofl", "apache", "ufl", "cc-by-sa"]
_GF_DIR_TO_LICENSE = {
    "ofl": "OFL-1.1",
    "apache": "Apache-2.0",
    "ufl": "Ubuntu Font License 1.0",
    "cc-by-sa": "CC-BY-SA",
}
_GF_METADATA_LICENSE_MAP = {
    "OFL": "OFL-1.1",
    "APACHE2": "Apache-2.0",
    "UFL": "Ubuntu Font License 1.0",
}


def _gf_family_slug(url: str) -> str:
    """从 fonts.google.com/specimen/<Family> 解析 family slug（小写去非字母数字）。"""
    path = urlparse(url).path
    seg = path.rstrip("/").split("/")[-1]
    family = unquote(seg).replace("+", " ")
    return re.sub(r"[^a-z0-9]", "", family.lower())


_GF_LICENSE_NAMES = ("OFL.TXT", "UFL.TXT", "LICENSE.TXT", "LICENCE.TXT", "LICENSE", "LICENCE")


def _gf_github_path(url: str):
    """Only explicit google/fonts family directories and their license files."""
    parsed = urlparse(str(url))
    parts = parsed.path.strip("/").split("/")
    if parsed.hostname != "github.com" or len(parts) not in (6, 7):
        return None
    owner, repo, kind, ref, directory, family, *file = parts
    if (owner.lower(), repo.lower()) != ("google", "fonts") or directory not in _GF_LICENSE_DIRS:
        return None
    if not all(re.fullmatch(r"[\w.-]+", part) and part not in (".", "..") for part in (ref, family)):
        return None
    if kind == "tree" and not file:
        return ref, directory, family, None
    if kind == "blob" and file and file[0].upper() in _GF_LICENSE_NAMES:
        return ref, directory, family, file[0]
    return None


def _metadata_notices(metadata):
    """Decode protobuf string fields, including escaped quotes and repeated faces."""
    for field in re.finditer(r'^\s*copyright:\s*("(?:[^"\\]|\\.)*")', metadata, re.MULTILINE):
        try:
            yield ast.literal_eval(field[1]).strip()
        except (ValueError, SyntaxError):
            continue


async def process_google_font(api, name, version, url) -> Dict[str, Any]:
    """Resolve an explicit GitHub location or look up a Google Fonts specimen."""
    from core.utils import prepare_license_text

    location = _gf_github_path(url)
    if location:
        ref, directory, slug, requested_file = location
        directories = [directory]
    else:
        ref, slug, requested_file = "main", _gf_family_slug(url), None
        directories = _GF_LICENSE_DIRS
    if not slug:
        return _make_result(name=name, version=version, url=url,
                            status="error", error="无法从 URL 解析 Google Fonts family")

    for directory in directories:
        base = f"{directory}/{slug}"
        endpoint = f"/repos/google/fonts/contents/{base}"
        try:
            listing = (await api._make_request(endpoint, params={"ref": ref}) if location
                       else await api._make_request(endpoint))
        except Exception as exc:
            if location and getattr(getattr(exc, "response", None), "status_code", None) != 404:
                raise
            continue
        if isinstance(listing, list) and listing:
            break
    else:
        return _make_result(name=name, version=version, url=url,
                            status="not_found", error=f"google/fonts 未找到字体目录: {slug} ({ref})")

    files = {item["name"].upper(): item["name"] for item in listing
             if item.get("name") and item.get("type", "file") == "file"}
    repo_url = f"https://github.com/google/fonts/tree/{ref}/{base}"
    if requested_file and requested_file not in files.values():
        return _make_result(name=name, version=version, url=url, repo_url=repo_url,
                            status="not_found", error=f"未找到指定许可文件: {requested_file}")
    filename = requested_file or next((files[f] for f in _GF_LICENSE_NAMES if f in files), None)
    metadata_file = files.get("METADATA.PB")

    async def read_file(path):
        if not path:
            return ""
        if location:
            # The shared GitHub client retries raw downloads via the contents API.
            return await api.get_file_content("google", "fonts", f"{base}/{path}", ref) or ""
        return await _fetch_html(f"https://raw.githubusercontent.com/google/fonts/{ref}/{base}/{path}") or ""

    license_text, metadata = await asyncio.gather(read_file(filename), read_file(metadata_file))
    meta_license = re.search(r'^\s*license:\s*"([^"]+)"', metadata, re.MULTILINE)
    has_file = bool(license_text.strip())
    if not has_file and not meta_license:
        return _make_result(name=name, version=version, url=url, repo_url=repo_url,
                            status="error" if filename or metadata_file else "skipped",
                            error=f"{base} 未取得许可证正文或 license 元数据")
    license_type = (_GF_METADATA_LICENSE_MAP.get(meta_license[1], meta_license[1]) if meta_license
                    else _GF_DIR_TO_LICENSE[directory])
    copyright_notice = await font_notice(
        name, license_text=license_text, metadata=_metadata_notices(metadata)
    )
    embedded_source = None
    if not copyright_notice:
        copyright_notice, embedded_source = await embedded_notice(
            name, github_fonts("google", "fonts", ref, base, listing)
        )

    evidence = filename if has_file else metadata_file
    result = _make_result(
        name=name, version=version, url=url, repo_url=repo_url,
        license_type=license_type, license_file_license=license_type,
        copyright_notice=copyright_notice,
        license_files=f"https://github.com/google/fonts/blob/{ref}/{base}/{evidence}",
        reason=f"依据 google/fonts/{base}/{evidence} 判定",
        source="google_fonts_repo",
    )
    result["license_text"] = prepare_license_text(license_text) if has_file else None
    if embedded_source:
        result["license_analysis"]["copyright_source"] = embedded_source
    result["resolved_version"] = ref
    return result


# ---------------------------------------------------------------------------
# Fontshare 适配器（每个字体的授权按官方 API 的 license_type 字段判定）
# ---------------------------------------------------------------------------
# Fontshare 同时提供两类免费字体：
#   itf_ffl  -> Closed Source，ITF Free Font License（ITF 自有）
#   sil_ofl  -> Open Source，SIL Open Font License（归各设计师/发布者所有）
# 因此不能一刀切，必须按官方目录里每个字体的 license_type 判定。
_FONTSHARE_API = "https://api.fontshare.com/v2/fonts"
_FONTSHARE_LICENSE_MAP = {
    "itf_ffl": "ITF Free Font License",
    "sil_ofl": "OFL-1.1",
}
_FONTSHARE_LICENSE_URL = {
    "itf_ffl": "https://www.fontshare.com/licenses/itf-ffl",
    "sil_ofl": "https://www.fontshare.com/licenses/ofl",
}
_fontshare_catalog: Optional[Dict[str, dict]] = None
_fontshare_lock = asyncio.Lock()


async def _load_fontshare_catalog() -> Dict[str, dict]:
    """加载并缓存 Fontshare 全量字体目录（slug -> font 元数据）。"""
    global _fontshare_catalog
    async with _fontshare_lock:
        if _fontshare_catalog:  # 仅在已成功缓存（非空）时复用
            return _fontshare_catalog
        catalog: Dict[str, dict] = {}
        try:
            async with httpx.AsyncClient(timeout=_HTTP_TIMEOUT, follow_redirects=True, headers=_UA) as client:
                offset = 0
                while True:
                    fonts = None
                    # 单页重试，规避代理/SSL 偶发抖动
                    for attempt in range(3):
                        try:
                            resp = await client.get(_FONTSHARE_API, params={"limit": 100, "offset": offset})
                            resp.raise_for_status()
                            fonts = resp.json().get("fonts", [])
                            break
                        except Exception as e:
                            if attempt == 2:
                                raise
                            await asyncio.sleep(1.5 * (attempt + 1))
                    for f in fonts:
                        if f.get("slug"):
                            catalog[f["slug"].lower()] = f
                    if len(fonts) < 100:
                        break
                    offset += 100
                    if offset > 2000:  # 安全上限
                        break
        except Exception as e:
            logger.warning(f"加载 Fontshare 目录失败: {type(e).__name__} {e}")
            # 不缓存失败结果，留待下次重试
            return catalog

        if catalog:
            _fontshare_catalog = catalog  # 仅缓存成功结果
        return catalog


async def process_fontshare_font(name, version, url) -> Dict[str, Any]:
    """按 Fontshare API 的 license_type 判定单个字体授权（itf_ffl / sil_ofl）。"""
    slug = urlparse(url).path.rstrip("/").split("/")[-1].lower()
    catalog = await _load_fontshare_catalog()
    font = catalog.get(slug)
    if not font:
        return _make_result(name=name, version=version, url=url, repo_url=url,
                            status="not_found",
                            error=f"Fontshare 目录中未找到 slug: {slug}", source="fontshare_api")

    lt = font.get("license_type")
    license_type = _FONTSHARE_LICENSE_MAP.get(lt, lt or "未知")
    designers = [d.get("name") for d in (font.get("designers") or []) if d.get("name")]
    publisher = (font.get("publisher") or {}).get("name")
    copyright_notice = ", ".join(designers) if designers else publisher

    license_terms = _FONTSHARE_LICENSE_URL.get(lt, "https://www.fontshare.com/licenses")
    kind = "开源 SIL OFL" if lt == "sil_ofl" else ("闭源 ITF FFL" if lt == "itf_ffl" else lt)
    return _make_result(
        name=name, version=version, url=url,
        repo_url=url,
        license_type=license_type,
        license_file_license=license_type,
        copyright_notice=copyright_notice,
        # 证据URL指向该字体页面；许可证条款文本见 reason 中的链接
        license_files=url,
        reason=f"Fontshare API license_type={lt}（{kind}），条款见 {license_terms}",
        source="fontshare_api",
    )


# ---------------------------------------------------------------------------
# 猫啃网适配器（结构化聚合站，定向片段抽取 + 小片段 LLM）
# ---------------------------------------------------------------------------
async def process_maoken_font(name, version, url) -> Dict[str, Any]:
    return await _process_font_page(name, version, url, "maoken_snippet_llm")


# ---------------------------------------------------------------------------
# 长尾通用适配器（爬虫 + 小片段 LLM）
# ---------------------------------------------------------------------------
async def process_generic_crawl_llm(name, version, url) -> Dict[str, Any]:
    """通用：抓正文 -> 关键词窗口截取 -> 小片段 LLM 抽取。"""
    return await _process_font_page(name, version, url, "generic_crawl_llm")


async def _process_font_page(name, version, url, source):
    html = await _fetch_html(url)
    if not html:
        return _make_result(name=name, version=version, url=url,
                            status="error", error="页面抓取失败",
                            source="maoken" if source == "maoken_snippet_llm" else source)
    soup = BeautifulSoup(html, "html.parser")
    text = _html_to_text(soup)
    snippet = extract_license_snippet(text)
    if not snippet.strip() and source == "generic_crawl_llm":
        return _make_result(name=name, version=version, url=url,
                            status="error", error="正文为空，无法抽取", source=source)
    extracted = await _llm_extract_license(name, url, snippet)
    # Keep the license input unchanged. Remove page furniture before selecting
    # either copyright evidence or font downloads, including footer-only links.
    for tag in soup.select("footer, [role='contentinfo'], #footer, .footer, .site-footer"):
        tag.decompose()
    body = extract_license_snippet(_html_to_text(soup))
    notice = await font_notice(name, webpage=body)
    embedded_source = None
    if not notice:
        notice, embedded_source = await embedded_notice(name, page_fonts(url, soup))
    result = _make_result(
        name=name, version=version, url=url,
        repo_url=url,
        license_type=extracted.get("license_type"),
        license_file_license=extracted.get("license_type"),
        copyright_notice=notice,
        license_files=url,  # 证据URL：实际抽取片段所在的来源页面
        reason=extracted.get("reason"),
        source=source,
    )
    if embedded_source:
        result["license_analysis"]["copyright_source"] = embedded_source
    return result


# ---------------------------------------------------------------------------
# GitHub README 自定义字体授权兜底
# ---------------------------------------------------------------------------
async def _github_readme_font_license(api, url: str, name, ref=None) -> Optional[Dict[str, Any]]:
    """当 GitHub 仓库无标准许可证时，抓取 README 用字体专用提示词抽取自定义授权。"""
    import base64
    parts = urlparse(str(url)).path.strip("/").split("/")
    if len(parts) < 2:
        return None
    owner, repo = parts[0], parts[1]
    endpoint = f"/repos/{owner}/{repo}/readme"
    try:
        if len(parts) > 2:
            from core.github_utils import parse_github_url, Kind
            _, path, kind = parse_github_url(url)
            if not path or not ref:
                return None
            directory = path.rpartition("/")[0] if kind == Kind.FILE else path
            if directory:
                endpoint += "/" + directory
            meta = await api._make_request(endpoint, params={"ref": ref})
            actual = meta.get("path", "")
            if actual.rpartition("/")[0] != directory or (kind == Kind.FILE and actual != path):
                return None
        else:
            meta = await api._make_request(endpoint)
    except Exception as e:
        logger.info(f"获取 README 失败 {owner}/{repo}: {type(e).__name__}")
        return None

    content = meta.get("content", "") or ""
    try:
        if meta.get("encoding") == "base64":
            content = base64.b64decode(content).decode("utf-8", "ignore")
    except Exception:
        return None
    if not content.strip():
        return None

    snippet = extract_license_snippet(content)
    if not snippet.strip():
        return None
    extracted = await _llm_extract_license(name, url, snippet)
    extracted["copyright_notice"] = await font_notice(name, readme=snippet)
    if len(parts) > 2:
        extracted["readme_url"] = f"https://github.com/{owner}/{repo}/blob/{ref}/{actual}"
    else:
        extracted["readme_url"] = meta.get("html_url") or f"https://github.com/{owner}/{repo}#readme"
    return extracted


# ---------------------------------------------------------------------------
# 分发器
# ---------------------------------------------------------------------------
async def process_font_entry(
    api,
    name: Optional[str],
    version: Optional[str],
    url: str,
) -> Dict[str, Any]:
    """处理单个字体条目，按来源站点路由到对应 handler。

    字体模式下不审查版本：字体没有软件包意义上的版本，统一忽略输入 version，
    GitHub 来源直接走默认分支（不触发版本匹配 / LLM 版本解析）。
    """
    category = classify_font_source(url)
    # 字体模式忽略版本，避免对 GitHub 来源做无意义的版本审查
    version = None
    logger.info(f"字体条目路由: name={name} category={category} url={url}（字体模式不审查版本）")

    try:
        if category == "github":
            from core.github_utils import process_github_repository, normalize_github_url
            # font_mode=True：多 license 文件时优先选治理字体本身的许可证（通常 OFL）
            result = await process_github_repository(
                api, normalize_github_url(url), version, name=name, font_mode=True
            )
            result["input_name"] = name
            result["input_url"] = url
            # 兜底：标准 SPDX 分析没识别出授权，但 README 里可能写了自定义字体授权
            # （CJK 免费字体常把「免费商用」等条款写在 README，而非标准 LICENSE 文件）
            if not result.get("license_type") and not result.get("license_file_license"):
                fb = await _github_readme_font_license(api, url, name, result.get("resolved_version"))
                if fb and fb.get("license_type") and fb.get("license_type") != "未知":
                    result["license_type"] = fb.get("license_type")
                    result["license_file_license"] = fb.get("license_type")
                    if not result.get("copyright_notice"):
                        result["copyright_notice"] = fb.get("copyright_notice")
                    if not result.get("license_files"):
                        result["license_files"] = fb.get("readme_url")
                    analysis = result.get("license_analysis")
                    if not isinstance(analysis, dict):
                        analysis = {}
                    analysis["license_determination_reason"] = (
                        "标准 SPDX 未识别，依据 README 自定义字体授权抽取：" + (fb.get("reason") or "")
                    )
                    analysis["license_source"] = "github_readme_font_llm"
                    result["license_analysis"] = analysis
            return result

        if category == "google_fonts":
            return await process_google_font(api, name, version, url)

        if category == "fontshare":
            return await process_fontshare_font(name, version, url)

        if category == "maoken":
            return await process_maoken_font(name, version, url)

        return await process_generic_crawl_llm(name, version, url)

    except Exception as e:
        logger.error(f"字体处理失败 [{category}] {url}: {e}", exc_info=True)
        return _make_result(name=name, version=version, url=url,
                            status="error", error=f"{type(e).__name__}: {e}", source=category)
