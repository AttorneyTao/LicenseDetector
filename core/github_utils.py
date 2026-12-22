
from datetime import datetime
import os
import logging
from urllib.parse import urlparse, quote
import requests
import time
from typing import Optional, Tuple, List, Dict, Any
from enum import Enum
import yaml
from dotenv import load_dotenv
import re
import json
import httpx  # 新增：导入 httpx
import asyncio  # 新增：导入 asyncio
import random  # 限流等待抖动，避免并发任务在重置时刻齐发
from httpx import AsyncClient
import aiofiles
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception
from core.npm_utils import is_npm_package_url, process_npm_repository
from core.pypi_utils import process_pypi_repository, resolve_pythonhosted_reference
from . import copyright_scope
from core.utils import analyze_license_content, construct_copyright_notice, find_license_files, find_readme, find_top_level_thirdparty_dirs, is_sha_version, analyze_license_content_async, construct_copyright_notice_async, find_license_files_detailed, prepare_license_text, is_purl, parse_purl, purl_to_url, is_blank_value
from core.nuget_utils import process_nuget_packages, check_if_nuget_package_exists
from core.github_license import FileEvidence, project_declaration, select_project_files, verified_project_analysis
from core.utils import licenses_disagree
from core.llm_service import complete_sync, complete_async
import platform
from openai import AsyncOpenAI

class Kind(Enum):
    REPO = "REPO"
    DIR = "DIR"
    FILE = "FILE"


#==============================================================================
from .config import LLM_CONFIG

load_dotenv()
USE_LLM = os.getenv("USE_LLM", "true").lower() == "true"
with open("prompts.yaml", "r", encoding="utf-8") as f:
    PROMPTS = yaml.safe_load(f)

logger = logging.getLogger('main')
llm_logger = logging.getLogger('llm_interaction')


def _rate_limit_wait_seconds(response: httpx.Response) -> Optional[float]:
    """判断响应是否为限流（主限流/次限流），是则返回应等待的秒数，否则返回 None。

    优先级：Retry-After 头 > X-RateLimit-Remaining=0 时的 X-RateLimit-Reset
    > 响应文本含 "rate limit"（次限流场景通常无可靠重置时间，退避 60s）。
    """
    if response.status_code not in (403, 429):
        return None
    retry_after = response.headers.get("Retry-After")
    if retry_after:
        try:
            return max(float(retry_after), 1.0)
        except ValueError:
            pass
    if response.headers.get("X-RateLimit-Remaining") == "0":
        try:
            reset_time = int(response.headers.get("X-RateLimit-Reset", "0"))
        except ValueError:
            reset_time = 0
        if reset_time > 0:
            return max(reset_time - time.time(), 0) + 2
    if "rate limit" in response.text.lower():
        # 次限流（secondary rate limit）：GitHub 官方建议至少等待 60s
        return 60.0
    return None


def _is_retryable_request_error(exc: BaseException) -> bool:
    """判断 GitHub API 请求异常是否值得重试。

    不重试确定性的 4xx 客户端错误（如 404 未找到）；仅对限流(403/429)、
    请求超时(408)、5xx 服务端错误以及网络层错误重试。
    """
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if 400 <= code < 500 and code not in (403, 408, 429):
            return False
        return True
    # 网络/连接/超时等错误：可重试
    return isinstance(exc, httpx.RequestError)


def _extract_status_code(exc: BaseException):
    """从异常（含被 tenacity RetryError 包裹的情况）中提取 HTTP 状态码，取不到返回 None。"""
    seen = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, httpx.HTTPStatusError):
            return cur.response.status_code
        # tenacity RetryError 把最后一次尝试挂在 last_attempt 上
        last_attempt = getattr(cur, "last_attempt", None)
        if last_attempt is not None:
            try:
                inner = last_attempt.exception()
                if inner is not None and id(inner) not in seen:
                    cur = inner
                    continue
            except Exception:
                pass
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return None


def _candidate_repo_names(name: Any, exclude: str = "") -> List[str]:
    """从 name 列提取可能的 GitHub 仓库名候选，用于 get_repo_info 404 后的兜底重试。

    name 列不一定是裸仓库名——Go 模块路径（github.com/owner/repo/v2）、
    Maven group:artifact（org.apache.hive:hive-storage-api）、带协议的 URL
    都常见，直接拼 /repos/{owner}/{name} 必然 404。这里按优先级生成候选：
    路径/URL 末段（先剥 Go 语义版本后缀 /vN）→ 冒号后的 artifact 段 → 原值。
    纯版本号段（v2、v3…）与形态非法的值直接丢弃。
    """
    if is_blank_value(name):
        return []
    text = str(name).strip()
    candidates: List[str] = []

    def _add(value: str) -> None:
        value = (value or "").strip().strip("/")
        if not value or value == exclude or value in candidates:
            return
        if re.fullmatch(r"v\d+", value):  # 版本号段不是仓库名
            return
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", value):
            candidates.append(value)

    # 路径 / URL 形式：先剥协议与 Go 语义版本后缀，再取末段
    stripped = re.sub(r"^https?://", "", text)
    stripped = re.sub(r"/v(?:[2-9]|[1-9]\d+)$", "", stripped)
    if "/" in stripped:
        parts = [p for p in stripped.split("/") if p]
        if parts:
            _add(parts[-1])
    # 冒号形式（Maven group:artifact）：取 artifact 段
    if ":" in text:
        _add(text.split(":")[-1])
    # 原值兜底（裸仓库名场景）
    _add(text)
    return candidates


def normalize_github_url(url: str) -> str:
    """如果是 github.com/xxx/yyy 但没有协议头，自动补全为 https://github.com/xxx/yyy"""
    if not isinstance(url, str):
        return "" if url is None else str(url)
    url = url.strip()
    # Strip Excel-encoded carriage returns (_x000D_ / _x000d_) and real CR/LF
    url = re.sub(r'_x000[dD]_', '', url).strip()
    if url.startswith("github.com/"):
        return "https://" + url
    return url


def resolve_input_ref(
    raw_url: Any,
    version: Optional[str] = None,
    name: Optional[str] = None,
) -> Tuple[str, Optional[str], Optional[str]]:
    """把一行输入归一为 (url, version, name)，兼容 purl 与普通 URL。

    非 purl 输入原样交给 :func:`normalize_github_url`，行为完全不变。
    purl 输入则翻译成对应生态既有的注册表 URL，并用 purl 自带的
    version / name 覆盖同名列（冲突时记 WARNING）；无法映射的 type
    保持原样透传，由下游 LLM 兜底查找 GitHub 仓库。

    Args:
        raw_url: 输入的 github_url 列原值，可能是 URL 或 purl。
        version: 输入的 version 列原值。
        name: 输入的 name 列原值。

    Returns:
        Tuple[str, Optional[str], Optional[str]]: 归一后的 URL、版本与组件名。
    """
    if not is_purl(raw_url):
        return normalize_github_url(raw_url), version, name

    purl = parse_purl(raw_url)
    if purl is None:
        logger.warning(f"purl 解析失败，按普通 URL 处理: {raw_url}")
        return normalize_github_url(raw_url), version, name

    resolved_url = purl_to_url(purl)
    if resolved_url:
        logger.info(f"purl 已解析: {raw_url} -> {resolved_url} (type={purl.type})")
    else:
        # 未覆盖的生态：原样透传，下游按非 GitHub URL 走 LLM 查找
        logger.warning(f"purl type 暂未支持映射，原样透传: {raw_url} (type={purl.type})")
        resolved_url = normalize_github_url(raw_url)

    if purl.subpath:
        logger.info(f"purl subpath 暂不参与定位，已忽略: {purl.subpath} ({raw_url})")

    resolved_version = version
    if purl.version:
        if not is_blank_value(version) and str(version).strip() != purl.version:
            logger.warning(
                f"version 列 ({version}) 与 purl 版本 ({purl.version}) 不一致，以 purl 为准: {raw_url}"
            )
        resolved_version = purl.version

    if not is_blank_value(name) and str(name).strip() != purl.component_name:
        logger.warning(
            f"name 列 ({name}) 与 purl 包名 ({purl.component_name}) 不一致，以 purl 为准: {raw_url}"
        )
    resolved_name = purl.component_name

    return resolved_url, resolved_version, resolved_name


class GitHubAPI:
    """
    A client class for interacting with the GitHub API.
    
    This class provides methods to interact with GitHub's REST API, including:
    - Authentication using GitHub tokens with proper header management
    - Rate limit handling with automatic retry and wait mechanisms
    - Repository information retrieval including metadata and structure
    - License information retrieval with fallback mechanisms
    - Branch and tag management with version resolution
    - Proxy support with automatic fallback to direct connection
    
    The class implements robust error handling and logging for all operations.
    
    Attributes:
        BASE_URL (str): The base URL for GitHub's API (https://api.github.com)
        token (str): GitHub authentication token loaded from environment
        headers (dict): HTTP headers including authentication and API version
        session (requests.Session): HTTP session for making requests with proxy support
    """
    
    BASE_URL = "https://api.github.com"
    
    def __init__(self):  # 改回同步初始化
        """同步初始化基本属性"""
        import requests
        self.headers = {
            "Accept": "application/vnd.github.v3+json",
            "Authorization": f"token {os.getenv('GITHUB_TOKEN')}"
        }
        # 初始化 session
        self.session = requests.Session()
        self.session.headers.update(self.headers)
    
    async def initialize(self):  # 新增异步初始化方法
        """异步初始化和测试连接"""
        try:
            logger.info("Testing GitHub API connection...")
            await self._make_request("/rate_limit")
            logger.info("GitHub API connection successful")
        except Exception as e:
            logger.error(f"Failed to connect to GitHub API: {str(e)}")
            raise

    async def close(self):  # 关闭底层 HTTP session，供 API shutdown 调用
        """释放资源：关闭 requests session"""
        try:
            if getattr(self, "session", None) is not None:
                self.session.close()
        except Exception as e:
            logger.warning(f"关闭 GitHub API session 时出错: {e}")

    def _make_request_sync(self, endpoint: str, params: Optional[Dict] = None) -> Dict:
        """
        Makes an authenticated request to the GitHub API with rate limit handling.
        
        This method implements:
        - Automatic rate limit detection and handling
        - Request retry logic with exponential backoff
        - Proper error handling and logging
        - Response validation and JSON parsing
        
        Args:
            endpoint (str): The API endpoint to request (e.g., '/repos/owner/repo')
            params (Optional[Dict]): Query parameters for the request
                Example: {'ref': 'main', 'recursive': '1'}
            
        Returns:
            Dict: The JSON response from the API
            
        Raises:
            requests.exceptions.HTTPError: If the request fails with a non-200 status code
            requests.exceptions.RequestException: For network or connection errors
            ValueError: If the response cannot be parsed as JSON
        """
        # Construct the full API URL
        url = f"{self.BASE_URL}{endpoint}"
        logger.debug(f"Making request to: {url}")
        if params:
            logger.debug(f"Request parameters: {params}")
        
        # Implement rate limit handling with retry logic
        while True:
            response = self.session.get(url, params=params)
            # 限流（含 429 / Retry-After / 次限流）：等待配额恢复后重发
            wait_seconds = _rate_limit_wait_seconds(response)
            if wait_seconds is not None:
                wait_total = wait_seconds + random.uniform(0, 5)
                logger.warning(f"Rate limited. Waiting {wait_total:.0f} seconds...")
                time.sleep(wait_total)
                continue
            response.raise_for_status()
            logger.debug(f"Request successful. Status code: {response.status_code}")
            return response.json()

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(lambda e: _is_retryable_request_error(e)),
    )
    async def _make_request(self, endpoint: str, params: Optional[Dict] = None) -> Dict[str, Any]:
        """
        异步请求处理，包含速率限制处理和自动重定向。

        限流（403/429 且确认为 rate limit）时不抛错、不消耗 tenacity 重试次数，
        而是按 X-RateLimit-Reset / Retry-After 原地等待配额恢复后继续（与同步版
        _make_request_sync 行为一致）。明确的 4xx 客户端错误（如 404）不重试——
        这类错误是确定性的，重试只会浪费退避时间，且会把原始 HTTPStatusError
        包成 RetryError、干扰调用方的 404 判定。仅对非限流的 403/429、超时(408)、
        5xx 与网络错误重试。
        """
        url = f"{self.BASE_URL}{endpoint}"
        logger.debug(f"Making request to: {url}")
        if params:
            logger.debug(f"Request parameters: {params}")

        while True:
            async with AsyncClient(timeout=30.0, follow_redirects=True) as client:
                response = await client.get(
                    url,
                    params=params,
                    headers=self.headers
                )
            # 限流：等待配额恢复后再发，不消耗外层重试次数
            wait_seconds = _rate_limit_wait_seconds(response)
            if wait_seconds is not None:
                # 加随机抖动，避免并发任务在重置时刻齐发再次触发限流
                wait_total = wait_seconds + random.uniform(0, 5)
                logger.warning(
                    f"GitHub API rate limited on {endpoint} "
                    f"(status {response.status_code}). Waiting {wait_total:.0f}s for quota reset..."
                )
                await asyncio.sleep(wait_total)
                continue
            # 如果不是 2xx，记录并抛出异常
            if response.status_code in (301, 302, 307, 308):
                logger.warning(f"Redirected ({response.status_code}) to: {response.headers.get('location')}")
            if not (200 <= response.status_code < 300):
                # 4xx（如 404 无许可证）多为预期情况，由调用方处理，降级为 debug，避免噪声
                if 400 <= response.status_code < 500:
                    logger.debug(f"GitHub API client error: {response.status_code} {endpoint}")
                else:
                    logger.error(f"GitHub API request failed: {response.status_code} {response.text}")
                response.raise_for_status()
            return response.json()
    async def get_file_content(self, owner: str, repo: str, path: str, ref: str) -> Optional[str]:
        """获取文件内容，包含超时和重试机制。

        先走 raw.githubusercontent.com（不消耗 API 配额），失败时（该域名对未认证请求
        按 IP 限流，代理出口常见 429）回退到带 token 的 contents API。
        """
        max_retries = 3
        timeout = 30.0

        for attempt in range(max_retries):
            try:
                # 获取代理设置
                proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')

                # 配置超时和代理设置
                client_kwargs = {
                    'timeout': timeout,
                    'limits': httpx.Limits(max_keepalive_connections=5, max_connections=10)
                }

                # 如果有代理设置，添加到client配置中（httpx>=0.28 参数名为 proxy）
                if proxy:
                    client_kwargs['proxy'] = proxy

                async with AsyncClient(**client_kwargs) as client:
                    raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
                    logger.debug(f"Attempting to fetch: {raw_url} (attempt {attempt + 1}/{max_retries})")

                    response = await client.get(raw_url)
                    response.raise_for_status()
                    return response.text

            except httpx.HTTPStatusError as e:
                # 429/403 等状态错误重试大概率无效（按 IP 限流），直接回退 contents API
                logger.warning(f"Raw fetch failed with status {e.response.status_code} for {path}, falling back to contents API")
                break

            except httpx.ConnectTimeout as e:
                logger.warning(f"Connection timeout on attempt {attempt + 1}/{max_retries} for {path}: {str(e)}")
                if attempt == max_retries - 1:  # 最后一次尝试
                    logger.error(f"All {max_retries} raw attempts failed for {path}, falling back to contents API")
                    break
                # 等待后重试
                await asyncio.sleep(2 ** attempt)  # 指数退避

            except httpx.RequestError as e:
                logger.warning(f"Request error on attempt {attempt + 1}/{max_retries} for {path}: {str(e)}")
                if attempt == max_retries - 1:
                    break
                await asyncio.sleep(1)

            except Exception as e:
                logger.error(f"Unexpected error fetching {path}: {str(e)}")
                break

        # 回退：带认证的 GitHub contents API（限流额度随 token，5000/h）
        try:
            data = await self._make_request(
                f"/repos/{owner}/{repo}/contents/{path}", params={"ref": ref}
            )
            if isinstance(data, dict) and data.get("content"):
                import base64
                content = base64.b64decode(data["content"]).decode("utf-8", errors="replace")
                logger.debug(f"Fetched {path} via contents API fallback")
                return content
        except Exception as e:
            logger.warning(f"Contents API fallback failed for {path}: {str(e)}")

        return None

    def get_repo_info_sync(self, owner: str, repo: str) -> Dict:
        """
        Retrieves detailed information about a GitHub repository.
        
        This method fetches:
        - Repository metadata (name, description, etc.)
        - Default branch information
        - Repository statistics
        - Owner information
        - Repository settings
        
        Args:
            owner (str): Repository owner/organization name
            repo (str): Repository name
            
        Returns:
            Dict: Repository information including:
                - name: Repository name
                - description: Repository description
                - default_branch: Default branch name
                - owner: Owner information
                - created_at: Creation timestamp
                - updated_at: Last update timestamp
                - stars_count: Number of stars
                - forks_count: Number of forks
        """
        logger.info(f"Fetching repository info for {owner}/{repo}")
        result = self._make_request(f"/repos/{owner}/{repo}")
        return result if isinstance(result, dict) else {}

    async def get_repo_info(self, owner: str, repo: str) -> Dict:
        """
        异步获取仓库信息
        """
        logger.info(f"Fetching repository info for {owner}/{repo}")
        try:
            return await self._make_request(f"/repos/{owner}/{repo}")
        except Exception as e:
            logger.error(f"Error fetching repo info for {owner}/{repo}: {str(e)}")
            raise

    def get_branches_sync(self, owner: str, repo: str) -> List[Dict[str, Any]]:
        """
        Retrieves all branches for a repository.
        
        This method fetches:
        - Branch names
        - Commit SHAs
        - Protection rules
        - Latest commit information
        
        Args:
            owner (str): Repository owner/organization name
            repo (str): Repository name
            
        Returns:
            List[Dict]: List of branch information, each containing:
                - name: Branch name
                - commit: Latest commit information
                - protected: Whether branch is protected
                - protection_url: URL to protection rules
        """
        logger.info(f"Fetching branches for {owner}/{repo}")
        result = self._make_request(f"/repos/{owner}/{repo}/branches")
        return result if isinstance(result, list) else []

    async def get_branches(self, owner: str, repo: str) -> List[Dict[str, Any]]:
        logger.info(f"Fetching branches for {owner}/{repo}")
        result = await self._make_request(f"/repos/{owner}/{repo}/branches")
        return result if isinstance(result, list) else []

    def get_tags_sync(self, owner: str, repo: str) -> List[Dict[str, Any]]:
        """
        Retrieves all tags for a repository, handling pagination.

        This method fetches:
        - Tag names
        - Commit SHAs
        - Tag creation information
        - Tag message/description

        Args:
            owner (str): Repository owner/organization name
            repo (str): Repository name

        Returns:
            List[Dict]: List of tag information, each containing:
                - name: Tag name
                - commit: Commit information
                - zipball_url: URL to download zip archive
                - tarball_url: URL to download tar archive
        """
        logger.info(f"Fetching tags for {owner}/{repo} (with pagination)")
        tags: List[Dict] = []
        page = 1
        per_page = 100
        
        while True:
            response = self._make_request(
                f"/repos/{owner}/{repo}/tags",
                params={"per_page": per_page, "page": page}
            )
            if not response:
                break
            if isinstance(response, dict):
                # Defensive: sometimes API returns dict with 'message' on error
                logger.warning(f"Unexpected response format when fetching tags: {response}")
                break
            if isinstance(response, list):
                tags.extend(response)
            if isinstance(response, list) and len(response) < per_page:
                break
            page += 1
        return tags

    async def get_tags(self, owner: str, repo: str) -> List[Dict[str, Any]]:
        """
        异步获取所有 tags
        """
        logger.info(f"Fetching tags for {owner}/{repo} (with pagination)")
        tags = []
        page = 1
        per_page = 100
        
        while True:
            response = await self._make_request(
                f"/repos/{owner}/{repo}/tags",
                params={"per_page": per_page, "page": page}
            )
            if not response:
                break
            if isinstance(response, dict):
                logger.warning(f"Unexpected response format when fetching tags: {response}")
                break
            if isinstance(response, list):
                tags.extend(response)
            if isinstance(response, list) and len(response) < per_page:
                break
            page += 1
        return tags

    async def get_tag_ref(self, owner: str, repo: str, tag: str) -> Optional[Dict[str, Any]]:
        """
        精确查询单个 tag 的 ref（GET /repos/{owner}/{repo}/git/ref/tags/{tag}）。

        用于在不分页拉取全部 tag 的前提下做精确版本命中，避免在 tag 数巨大的仓库
        （如 tencentcloud/tencentcloud-sdk-go，3 万多个 tag）上翻完全部分页导致卡死。

        命中返回 ref 对象（dict，含 'ref' 字段）；未找到(404)、前缀匹配(返回 list)
        或任何其他错误一律返回 None，由调用方回退到全量分页逻辑。
        """
        endpoint = f"/repos/{owner}/{repo}/git/ref/tags/{quote(tag, safe='')}"
        try:
            result = await self._make_request(endpoint)
        except Exception as e:
            logger.debug(f"Exact tag ref lookup miss for {owner}/{repo}@{tag}: {e}")
            return None
        # 精确命中返回 dict（含 'ref'）；前缀匹配时 API 返回 list，视为非精确命中
        if isinstance(result, dict) and result.get("ref"):
            return result
        return None

    def get_tree_sync(self, owner: str, repo: str, sha: str) -> Dict:
        """
        Retrieves the complete repository tree structure.
        
        This method fetches:
        - File and directory structure
        - File modes and types
        - File sizes
        - SHA hashes
        - URLs for each item
        
        Args:
            owner (str): Repository owner/organization name
            repo (str): Repository name
            sha (str): Commit SHA or branch name to get tree for
            
        Returns:
            Dict: Repository tree structure containing:
                - sha: Tree SHA
                - url: API URL for the tree
                - tree: List of tree items, each containing:
                    - path: File/directory path
                    - mode: File mode
                    - type: Item type (blob/tree)
                    - sha: Item SHA
                    - size: File size (for blobs)
                    - url: API URL for the item
        """
        logger.info(f"Fetching tree for {owner}/{repo} at {sha}")
        result = self._make_request(f"/repos/{owner}/{repo}/git/trees/{sha}", {"recursive": "1"})
        return result if isinstance(result, dict) else {}

    async def get_tree(self, owner: str, repo: str, sha: str) -> Dict:
        logger.info(f"Fetching tree for {owner}/{repo} at {sha}")
        return await self._make_request(f"/repos/{owner}/{repo}/git/trees/{sha}", {"recursive": "1"})

    def get_license_sync(self, owner: str, repo: str, ref: Optional[str] = None) -> Optional[Dict]:
        """
        Retrieves license information for a repository.
        
        This method:
        - Checks for LICENSE file in repository
        - Detects license type using GitHub's license detection
        - Retrieves license content
        - Provides license metadata
        
        Args:
            owner (str): Repository owner/organization name
            repo (str): Repository name
            ref (Optional[str]): Reference (branch/tag/commit) to check license for
            
        Returns:
            Optional[Dict]: License information if found, containing:
                - name: License name
                - path: Path to license file
                - sha: License file SHA
                - size: License file size
                - url: URL to license file
                - html_url: Web URL for license file
                - git_url: Git URL for license file
                - download_url: Raw content URL
                - type: File type
                - content: Base64 encoded content
                - encoding: Content encoding
                - _links: Related URLs
                - license: License metadata including:
                    - key: License identifier
                    - name: License name
                    - spdx_id: SPDX identifier
                    - url: License URL
                    - node_id: GitHub node ID
            None if no license is found
        """
        logger.info(f"Fetching license info for {owner}/{repo} at ref: {ref}")
        try:
            # Add ref parameter if specified
            params = {"ref": ref} if ref else None
            result = self._make_request(f"/repos/{owner}/{repo}/license", params=params)
            return result if isinstance(result, dict) else None
        except Exception as e:
            # Handle 404 (no license found) gracefully
            if "404" in str(e):
                logger.warning(f"No license found for {owner}/{repo}")
                return None
            logger.error(f"Error fetching license: {str(e)}")
            raise
    async def get_license(self, owner: str, repo: str, ref: Optional[str] = None) -> Optional[Dict]:
        logger.info(f"Fetching license info for {owner}/{repo} at ref: {ref}")
        try:
            params = {"ref": ref} if ref else None
            return await self._make_request(f"/repos/{owner}/{repo}/license", params=params)
        except Exception as e:
            # 404 表示该仓库没有 GitHub 自动识别的许可证，属预期情况，优雅返回 None
            # （兼容被 tenacity RetryError 包裹或字符串中含 404 的情况）
            if _extract_status_code(e) == 404 or "404" in str(e):
                logger.info(f"No GitHub-detected license for {owner}/{repo}")
                return None
            logger.error(f"Error fetching license: {str(e)}")
            raise

def find_github_url_from_package_url_sync(package_url: str) -> Optional[str]:
    """
    Attempts to find a GitHub URL from a package URL.
    
    This function:
    - Uses LLM to analyze package URL
    - Supports multiple package managers
    - Provides confidence scores
    - Handles different URL formats
    
    Args:
        package_url (str): Package URL
            Examples:
            - npm: https://www.npmjs.com/package/package-name
            - maven: https://mvnrepository.com/artifact/group/artifact
            - pypi: https://pypi.org/project/package-name
            
    Returns:
        Optional[str]: GitHub URL if found, None otherwise
            Example: "https://github.com/owner/repo"
    """
    if not USE_LLM:
        logger.info("LLM is disabled, skipping GitHub URL lookup")
        return None
        
    try:
        # prompt = """
        # Given the following package URL, find the corresponding GitHub repository URL if it exists.
        # Package URL: {package_url}
        
        # Return the result in JSON format:
        # {{
        #     "github_url": "https://github.com/owner/repo if found, otherwise null",
        #     "confidence": 0.0-1.0
        # }}
        
        # Only return a GitHub URL if you are confident it is the correct repository.
        # If you are not sure, return null.
        # """
        prompt = PROMPTS["github_url_finder"].format(package_url=package_url)
        
        llm_logger.info("GitHub URL Lookup Request:")
        llm_logger.info(f"Prompt: {prompt}")
        
        response = complete_sync("github_url_finder", prompt)
        
        llm_logger.info("GitHub URL Lookup Response:")
        llm_logger.info(f"Response: {response}")
        
        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                github_url = result.get("github_url")
                confidence = result.get("confidence", 0.0)
                
                llm_logger.info(f"Found GitHub URL: {github_url} with confidence {confidence}")
                
                if github_url and confidence >= 0.7:  # Only accept if confidence is high enough
                    return github_url
                else:
                    llm_logger.info(f"No confident GitHub URL match found (confidence: {confidence})")
            else:
                llm_logger.warning("No JSON found in GitHub URL lookup response")
    except Exception as e:
        llm_logger.error(f"Failed to find GitHub URL: {str(e)}", exc_info=True)
    return None


async def select_primary_license_file(license_files_detailed: List[Dict[str, str]], font_mode: bool = False) -> Optional[Dict[str, str]]:
    """
    使用LLM选择最可能的主要项目级license文件

    Args:
        license_files_detailed: license文件详细信息列表，每个元素包含path, filename, url, directory
        font_mode: 字体模式。为 True 时使用字体专用提示词，优先选择「治理字体本身」的
            许可证（通常是 OFL / 根目录 LICENSE），而非构建脚本/依赖的许可证。

    Returns:
        选中的主要license文件信息，如果没有或选择失败则返回None
    """
    if not license_files_detailed:
        return None

    if len(license_files_detailed) == 1:
        return license_files_detailed[0]

    if not USE_LLM:
        logger.info("LLM is disabled, using first license file as fallback")
        return license_files_detailed[0]
    
    # 准备license文件信息给LLM
    license_info_text = []
    for i, file_info in enumerate(license_files_detailed, 1):
        path = file_info['path']
        directory = file_info['directory']
        filename = file_info['filename']
        
        info_line = f"{i}. Path: {path}"
        if directory:
            info_line += f" (Directory: {directory})"
        else:
            info_line += " (Root directory)"
        info_line += f" | Filename: {filename}"
        license_info_text.append(info_line)
    
    license_files_info = "\n".join(license_info_text)

    prompt_key = "font_license_priority_selector" if font_mode else "license_priority_selector"
    prompt = PROMPTS[prompt_key].format(license_files_info=license_files_info)
    
    llm_logger.info("License Priority Selection Request:")
    llm_logger.info(f"Prompt: {prompt}")
    
    try:
        task = "font_license_selector" if font_mode else "license_selector"
        response = complete_sync(
            task, prompt,
            context={"candidates": [item["path"] for item in license_files_detailed]},
        )
        
        llm_logger.info("License Priority Selection Response:")
        llm_logger.info(f"Response: {response}")
        
        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                primary_license_path = result.get("primary_license_path")
                confidence = result.get("confidence", 0.0)
                reasoning = result.get("reasoning", "")
                
                llm_logger.info(f"Selected primary license: {primary_license_path} with confidence {confidence}")
                llm_logger.info(f"Reasoning: {reasoning}")
                
                # 查找匹配的license文件
                for file_info in license_files_detailed:
                    if file_info['path'] == primary_license_path:
                        logger.info(f"Successfully selected primary license file: {primary_license_path}")
                        return file_info
                
                logger.warning(f"LLM selected path {primary_license_path} not found in license files list")
            else:
                llm_logger.warning("No JSON found in license priority selection response")
    except Exception as e:
        # 特别处理异步事件循环错误
        if "This event loop is already running" in str(e):
            llm_logger.warning("Event loop conflict detected - falling back to heuristic selection")
        else:
            llm_logger.error(f"Failed to select primary license file: {str(e)}", exc_info=True)
    
    # 降级处理：如果LLM选择失败，使用简单的启发式规则
    logger.info("Falling back to heuristic license file selection")
    
    # 优先选择根目录的license文件
    root_licenses = [f for f in license_files_detailed if not f['directory']]
    if root_licenses:
        # 在根目录license中，优先选择标准命名的文件
        priority_names = ['license', 'license.txt', 'license.md', 'copying', 'copying.txt']
        for priority_name in priority_names:
            for file_info in root_licenses:
                if file_info['filename'].lower() == priority_name:
                    logger.info(f"Selected license file by heuristic: {file_info['path']}")
                    return file_info
        # 如果没有标准命名，返回第一个根目录license
        logger.info(f"Selected first root license file: {root_licenses[0]['path']}")
        return root_licenses[0]
    
    # 如果没有根目录license，返回第一个
    logger.info(f"Selected first available license file: {license_files_detailed[0]['path']}")
    return license_files_detailed[0]


async def locate_component_license_dir(
    name: str,
    version: Optional[str],
    candidate_dirs: List[Dict[str, Any]],
    font_mode: bool = False,
) -> Optional[str]:
    """
    给定组件名和一组「各自包含 license 文件的子目录」，用 LLM 判断哪个子目录的
    license 治理该组件。用于替代脆弱的「目录尾段 == 组件名」精确匹配，使其能适配
    任意仓库组织形式（packages/<name>、packages/@scope/<name>、libs/<name> 等）。

    护栏：
    - 仅在存在候选子目录时调用；无候选直接返回 None。
    - LLM 返回的目录必须命中真实候选集合，否则忽略（防幻觉路径）。
    - 允许 LLM 返回 null/none/root 表示「无子目录匹配」，由调用方回落到仓库级 license。

    Returns:
        命中的子目录路径；若无明确匹配则返回 None。
    """
    if not candidate_dirs:
        return None
    if not USE_LLM:
        return None

    lines = []
    for i, c in enumerate(candidate_dirs, 1):
        files = ", ".join(c["filenames"])
        lines.append(f"{i}. Directory: {c['directory']} | License files: {files}")
    candidate_text = "\n".join(lines)

    prompt = PROMPTS["component_license_locator"].format(
        component_name=name,
        component_version=version or "unknown",
        candidate_dirs=candidate_text,
    )

    llm_logger.info("Component License Locator Request:")
    llm_logger.info(f"Prompt: {prompt}")

    try:
        response = complete_sync(
            "component_license_locator", prompt,
            context={"candidates": [item["directory"] for item in candidate_dirs]},
        )

        llm_logger.info("Component License Locator Response:")
        llm_logger.info(f"Response: {response}")

        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                chosen = result.get("license_directory")
                confidence = result.get("confidence", 0.0)
                reasoning = result.get("reasoning", "")

                llm_logger.info(f"Located component license dir: {chosen} (confidence {confidence})")
                llm_logger.info(f"Reasoning: {reasoning}")

                if chosen is None or str(chosen).strip().lower() in ("", "none", "null", "root"):
                    return None

                valid_dirs = {c["directory"] for c in candidate_dirs}
                if chosen in valid_dirs:
                    return chosen
                logger.warning(f"LLM-chosen license dir '{chosen}' not in candidate set, ignoring")
            else:
                llm_logger.warning("No JSON found in component license locator response")
    except Exception as e:
        if "This event loop is already running" in str(e):
            llm_logger.warning("Event loop conflict detected in component license locator")
        else:
            llm_logger.error(f"Failed to locate component license dir: {str(e)}", exc_info=True)

    return None


async def resolve_github_version(api: GitHubAPI, owner: str, repo: str, version: Optional[str], name: Optional[str] = None) -> Tuple[str, bool]:
    """
    First try text matching, fallback to Gemini LLM if no match.
    Supports "0.x" style ranges, "v" prefix, and case-insensitive matching.
    """
    version_resolve_logger = logging.getLogger('version_resolve')
    version_resolve_logger.info(f"Resolving version for {owner}/{repo}, requested version: {version}")

    # 新增：如果version是SHA，直接返回
    if version and is_sha_version(version):
        version_resolve_logger.info(f"Version {version} detected as SHA, using directly.")
        return version, False

    # 新增：处理 Go pseudo-version 的三种格式 (https://go.dev/ref/mod#pseudo-versions)
    #   form 1: vX.0.0-yyyymmddhhmmss-sha            (无更早的 tag)
    #   form 2: vX.Y.Z-pre.0.yyyymmddhhmmss-sha      (基于 pre-release tag)
    #   form 3: vX.Y.Z-0.yyyymmddhhmmss-sha          (基于 release tag, 例如 v1.3.2-0.20230802210424-5b0b94c5c0d3)
    # 仍优先返回 commit id（短 SHA）作为实际使用的版本信息
    if version:
        version_str = str(version).strip()
        match = re.match(
            r'^v?\d+\.\d+\.\d+(?:-[0-9A-Za-z.\-]*?)?[.\-](\d{14})-([a-f0-9]{7,40})$',
            version_str,
            re.IGNORECASE,
        )
        if match:
            sha = match.group(2)[:7]  # 取 commit 哈希前 7 位
            version_resolve_logger.info(f"Version {version} detected as Go pseudo-version, extracted SHA: {sha}")
            return sha, False

    # 快速路径：先用精确 tag ref 查询命中，避免在 tag 数巨大的仓库上分页拉取全部 tag 导致卡死。
    # 仅在指定了 version 时尝试；命中则直接返回，未命中则回退到下方的全量分页逻辑。
    if version:
        version_str = str(version).strip()
        version_no_v = version_str.lstrip("vV")
        # 候选 tag 名（保序去重）：原样、加 v 前缀、去 v 前缀
        exact_candidates: List[str] = []
        for cand in (version_str, f"v{version_no_v}", version_no_v):
            if cand and cand not in exact_candidates:
                exact_candidates.append(cand)
        for cand in exact_candidates:
            ref = await api.get_tag_ref(owner, repo, cand)
            if ref:
                version_resolve_logger.info(
                    f"Found exact tag via git ref (fast path): {cand} for requested {version}"
                )
                return cand, False
        version_resolve_logger.info(
            f"Exact tag ref fast path missed for {version}, falling back to full tag pagination"
        )

    # Get default branch
    repo_info = await api.get_repo_info(owner, repo)  # 添加 await
    # 安全获取 default_branch，没有则 fallback
    default_branch: str = repo_info.get("default_branch", "main")
    if not default_branch:
        # fallback 顺序：main > master > 第一个 branch > 'main'
        branches = await api.get_branches(owner, repo)
        branch_names = [b.get("name") for b in branches if "name" in b]
        if "main" in branch_names:
            default_branch = "main"
        elif "master" in branch_names:
            default_branch = "master"
        elif branch_names:
            default_branch = branch_names[0] if branch_names[0] else "main"
        else:
            default_branch = "main"
        logging.getLogger('version_resolve').warning(
            f"repo_info for {owner}/{repo} missing 'default_branch', fallback to: {default_branch}"
        )
    version_resolve_logger.info(f"Repository default branch: {default_branch}")

    # Get all branches and tags
    branches = await api.get_branches(owner, repo)
    tags = await api.get_tags(owner, repo)
    def extract_name(item):
        if isinstance(item, dict) and "name" in item:
            return item["name"]
        elif isinstance(item, str):
            return item
        return None
    branch_names = [extract_name(b) for b in branches]
    tag_names = [extract_name(t) for t in tags]
    candidate_versions = [n for n in branch_names if n] + [n for n in tag_names if n]
    version_resolve_logger.info(f"Candidate versions: {candidate_versions}")

    # No version specified, use default branch
    if not version:
        version_resolve_logger.info("No version specified, using default branch")
        return default_branch, True

    version_str = str(version).strip()
    version_str_lower = version_str.lower().lstrip("v")

    # 1. Exact match ignoring "v" prefix and case
    for candidate in candidate_versions:
        cand_lower = candidate.lower().lstrip("v")
        if version_str_lower == cand_lower:
            version_resolve_logger.info(f"Found exact version match (ignore v/case): {candidate}")
            return candidate, False

    # 2. Range match like "0.x"
    if version_str_lower.endswith(".x"):
        base = version_str_lower[:-2]
        for candidate in candidate_versions:
            cand_lower = candidate.lower().lstrip("v")
            if cand_lower.startswith(base + "."):
                version_resolve_logger.info(f"Found version range match: {candidate} for {version_str}")
                return candidate, False

    # 3. Name+version combined match for monorepos (e.g. "timing" + "1.0.2" -> "timing-v1.0.2")
    if name:
        name_lower = name.lower()
        for candidate in candidate_versions:
            cand_lower = candidate.lower()
            if name_lower in cand_lower and version_str_lower in cand_lower:
                version_resolve_logger.info(f"Found name+version combined match: {candidate} for name={name}, version={version_str}")
                return candidate, False

    # 4. Numeric-equivalence match with trailing-zero padding (e.g. "1.0" == "1.0.0", "1.25" == "1.25.0")
    #    只对「纯数字分段」的版本做补零后的数值元组相等比较；rc/dev/x/带后缀等非纯净 release 不参与，
    #    避免之前的裸子串匹配把 "1.0" 错配到 "1.0.x" 分支 / "1.25.0rc1" 这类预发布（甚至 "0.1.0"）上。
    def _ver_tuple(s):
        parts = []
        for p in s.lower().lstrip("v").split("."):
            if p.isdigit():
                parts.append(int(p))
            else:
                return None  # 含非纯数字段 → 不参与数值等价匹配
        return tuple(parts) if parts else None

    req_tuple = _ver_tuple(version_str)
    if req_tuple:
        for candidate in candidate_versions:
            cand_tuple = _ver_tuple(candidate)
            if cand_tuple is None:
                continue
            n = max(len(req_tuple), len(cand_tuple))
            if req_tuple + (0,) * (n - len(req_tuple)) == cand_tuple + (0,) * (n - len(cand_tuple)):
                version_resolve_logger.info(f"Found normalized version match: {candidate} for {version_str}")
                return candidate, False

    # 5. Fallback: LLM
    if USE_LLM:
        try:
            # prompt = f"""
            #             You are a GitHub repository version resolver.
            #             Here is the list of all available branches and tags (choose only from these):
            #             {candidate_versions}

            #             The user requested version string: {version}

            #             Please determine the most appropriate branch or tag name the user wants. Only return one value, and it must be strictly from the above list. Do not return SHA, explanations, or anything else.
            #             If you cannot determine or there is no suitable match, return "{default_branch}".

            #             Return in the following JSON format:
            #             {{
            #                 "resolved_version": "xxx",  // must be one of the candidates above
            #                 "used_default_branch": true/false  // whether the default branch was used
            #             }}
            # """
            prompt = PROMPTS["version_resolve"].format(
                candidate_versions=candidate_versions,
                version=version_str,
                default_branch=default_branch,
                name=name or ""
            )

            llm_logger.info("Version Resolve Request:")
            llm_logger.info(f"Prompt: {prompt}")
            version_resolve_logger.info("Version Resolve LLM Request:")

            response = complete_sync(
                "github_version", prompt,
                context={"candidates": candidate_versions, "default": default_branch},
            )
            llm_logger.info("Version Resolve Response:")
            llm_logger.info(f"Response: {response}")
            version_resolve_logger.info("Version Resolve LLM Response:")
            version_resolve_logger.info(f"Response: {response}")

            if response:
                json_match = re.search(r'\{.*\}', response, re.DOTALL)
                if json_match:
                    result = json.loads(json_match.group())
                    resolved_version = result.get("resolved_version", default_branch)
                    used_default_branch = result.get("used_default_branch", resolved_version == default_branch)
                    logger.info(f"LLM resolved version: {resolved_version}, used_default_branch: {used_default_branch}")
                    version_resolve_logger.info(f"LLM resolved version: {resolved_version}, used_default_branch: {used_default_branch}")
                    return resolved_version, used_default_branch
                else:
                    version_resolve_logger.warning("No JSON found in version resolve response")
        except Exception as e:
            if "This event loop is already running" in str(e):
                version_resolve_logger.warning("Event loop conflict detected during version resolution - falling back to default branch")
            else:
                version_resolve_logger.error(f"Failed to resolve version via LLM: {str(e)}", exc_info=True)

    # fallback
    version_resolve_logger.info("No version matched, using default branch")
    return default_branch, True


def parse_github_url(url: str) -> Tuple[str, str, Kind]:
    url = normalize_github_url(url)
    """
    Parses a GitHub URL into its components.

    This function handles:
    - Standard GitHub repository URLs
    - URLs with specific branches/tags
    - URLs pointing to specific files
    - URLs pointing to directories
    - URLs with query parameters

    Args:
        url (str): GitHub URL to parse
            Examples:
            - https://github.com/owner/repo
            - https://github.com/owner/repo/tree/branch
            - https://github.com/owner/repo/blob/branch/file.txt

    Returns:
        Tuple[str, str, Kind]: Tuple containing:
            - Repository URL (e.g., https://github.com/owner/repo)
            - Subpath within repository (e.g., src/main.py)
            - Kind of URL (REPO/DIR/FILE)

    Raises:
        ValueError: If URL is not a valid GitHub URL or has invalid format
    """
    logger.info(f"Parsing GitHub URL: {url}")
    # 新增：去掉.git后缀
    if url.endswith(".git"):
        url = url[:-4]
        logger.debug(f"Removed .git suffix, new url: {url}")
    parsed = urlparse(url)
    if parsed.netloc != "github.com":
        logger.error(f"Invalid domain: {parsed.netloc}")
        raise ValueError("Not a GitHub URL")

    path_parts = parsed.path.strip("/").split("/")
    if len(path_parts) < 2:
        logger.error(f"Invalid path parts: {path_parts}")
        raise ValueError("Invalid GitHub URL format")

    owner, repo = path_parts[:2]
    repo_url = f"https://github.com/{owner}/{repo}"

    if len(path_parts) <= 2:
        logger.debug(f"URL is a repository: {repo_url}")
        return repo_url, "", Kind.REPO

    # Strip GitHub URL navigation segments: tree/{ref}/path or blob/{ref}/path
    # path_parts[2] is 'tree'/'blob', path_parts[3] is the branch/tag ref
    if len(path_parts) > 4 and path_parts[2] in ('tree', 'blob'):
        sub_path = "/".join(path_parts[4:])
    else:
        sub_path = "/".join(path_parts[2:])

    if "." in path_parts[-1]:
        logger.debug(f"URL is a file: {repo_url}/{sub_path}")
        return repo_url, sub_path, Kind.FILE

    logger.debug(f"URL is a directory: {repo_url}/{sub_path}")
    return repo_url, sub_path, Kind.DIR


def draw_github_file_tree(tree_items: List[Dict], indent: str = "", is_last: bool = True, prefix: str = "") -> List[str]:
    """
    Generates a text representation of the repository file tree.

    This function:
    - Creates a hierarchical tree structure
    - Uses ASCII characters for tree visualization
    - Sorts items (directories first, then files)
    - Handles nested directories
    - Maintains proper indentation

    Args:
        tree_items (List[Dict]): List of tree items
            Each item should have:
            - path: Full path of the item
            - type: 'blob' for files, 'tree' for directories
        indent (str): Current indentation level
        is_last (bool): Whether this is the last item at current level
        prefix (str): Prefix for the current level

    Returns:
        List[str]: List of lines representing the tree structure
            Example:
            ├── src/
            │   ├── main.py
            │   └── utils.py
            └── README.md
    """
    lines = []

    # Sort items: directories first, then files, both alphabetically
    sorted_items = sorted(tree_items, key=lambda x: (x.get("type") != "tree", x.get("path", "").lower()))

    for i, item in enumerate(sorted_items):
        is_last_item = i == len(sorted_items) - 1
        current_prefix = prefix + ("└── " if is_last_item else "├── ")

        # Get the name from the path
        path = item.get("path", "")
        if not path:
            continue

        # Get just the last part of the path for display
        name = path.split("/")[-1]

        # Add the current item
        lines.append(f"{indent}{current_prefix}{name}")

        # If it's a directory, recursively process its contents
        if item.get("type") == "tree":
            # Find all items that are children of this directory
            children = [
                child for child in tree_items
                if child.get("path", "").startswith(path + "/")
                and len(child.get("path", "").split("/")) == len(path.split("/")) + 1
            ]

            if children:
                new_prefix = prefix + ("    " if is_last_item else "│   ")
                new_indent = indent + ("    " if is_last_item else "│   ")
                subtree = draw_github_file_tree(children, new_indent, is_last_item, new_prefix)
                lines.extend(subtree)

    return lines


async def save_github_tree_to_file(repo_url: str, version: str, tree_items: List[Dict], log_file: str = r"logs/repository_trees.log"):
    """
    Saves the repository tree structure to a log file.

    This function:
    - Generates tree structure using draw_file_tree
    - Adds metadata (repo URL, version, timestamp)
    - Appends to existing log file
    - Handles file encoding and errors

    Args:
        repo_url (str): Repository URL
        version (str): Version/branch name
        tree_items (List[Dict]): Tree structure to save
        log_file (str): Path to log file
            Default: "repository_trees.log"
    """
    logger.info(f"Saving tree structure for {repo_url} at version {version}")

    # Create the tree structure
    tree_lines = draw_github_file_tree(tree_items)

    # Format the output
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    output = [
        f"\n{'='*80}",
        f"Repository: {repo_url}",
        f"Version: {version}",
        f"Timestamp: {timestamp}",
        f"{'='*80}\n",
        *tree_lines,
        "\n"
    ]

    # Write to file
    try:
        async with aiofiles.open(log_file, "a", encoding="utf-8") as f:
            await f.write("\n".join(output))
        logger.debug(f"Tree structure saved to {log_file}")
    except Exception as e:
        logger.error(f"Failed to save tree structure: {str(e)}")


def get_file_content(api: GitHubAPI, owner: str, repo: str, path: str, ref: str) -> Optional[str]:
    """
    Retrieves the content of a file from GitHub.

    This function:
    - Converts GitHub web URLs to raw content URLs
    - Handles different file encodings
    - Implements error handling
    - Supports different reference types (branch/tag/commit)

    Args:
        api (GitHubAPI): GitHub API client
        owner (str): Repository owner
        repo (str): Repository name
        path (str): File path relative to repository root
        ref (str): Reference (branch/tag/commit)

    Returns:
        Optional[str]: File content if found, None otherwise
            Content is returned as a string with proper encoding
    """
    try:
        # Convert GitHub web URL to raw content URL
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{path}"
        response = requests.get(raw_url)
        response.raise_for_status()
        return response.text
    except Exception as e:
        logger.warning(f"Failed to get content for {path}: {str(e)}")
        return None





async def get_github_last_update_time(api: GitHubAPI, owner: str, repo: str, ref: str) -> str:
    """
    Gets the last update time for a repository reference.

    This function:
    - Fetches commit history
    - Extracts commit date
    - Handles different date formats
    - Provides fallback to current year

    Args:
        api (GitHubAPI): GitHub API client
        owner (str): Repository owner
        repo (str): Repository name
        ref (str): Reference (branch/tag/commit)

    Returns:
        str: Year of last update
            Example: "2024"
    """
    try:
        commits_result = await api._make_request(f"/repos/{owner}/{repo}/commits", {"sha": ref, "per_page": 1})
        if isinstance(commits_result, list) and len(commits_result) > 0:
            first_commit = commits_result[0]  # type: ignore
            if isinstance(first_commit, dict):
                commit_info = first_commit.get("commit", {})
                if isinstance(commit_info, dict):
                    author_info = commit_info.get("author", {})
                    if isinstance(author_info, dict):
                        commit_date = author_info.get("date", "")
                        if commit_date:
                            return commit_date.split("-")[0]
    except Exception as e:
        logger.warning(f"Failed to get last update time: {str(e)}")
    return str(datetime.now().year)


async def process_github_repository(
    api: GitHubAPI,
    github_url: str,
    version: Optional[str],
    license_keywords: List[str] = ["license", "licenses", "copying", "notice"],
    name: Optional[str] = None,
    font_mode: bool = False
) -> Dict[str, Any]:
    """
    Processes a GitHub repository to extract license information.
    Check project README declarations against same-version license files.
    """
    substep_logger = logging.getLogger('substep')
    url_logger = logging.getLogger('url')
    substep_logger.info(f"Starting repository processing: {github_url} (version: {version})")
    if isinstance(github_url, str) and urlparse(github_url).hostname == 'files.pythonhosted.org':
        reference = await resolve_pythonhosted_reference(github_url, version)
        if reference:
            github_url, version = reference
            substep_logger.info(f"Confirmed PyPI distribution URL; using registry: {github_url}")
    if is_npm_package_url(github_url):
        substep_logger.info(f"Detected npm registry URL: {github_url}, calling process_npm_repository()")
        npm_result = await process_npm_repository(github_url, version)
        if npm_result is not None and npm_result.get("status") != "error":
            return npm_result
        else:
            substep_logger.info("process_npm_repository returned None, continue with GitHub logic.")

    if isinstance(github_url, str) and github_url.startswith("https://pypi.org/"):
        substep_logger.info(f"Detected PyPI registry URL: {github_url}, calling process_pypi_repository()")
        pypi_result = await process_pypi_repository(github_url, version)
        if pypi_result is not None and pypi_result.get("status") != "error":
            return pypi_result
        else:
            substep_logger.info("process_pypi_repository返回 None，继续 GitHub 逻辑。")

    try:
        input_url = github_url

        # Step 1: Check if the URL is a GitHub URL
        substep_logger.info("Step 1/15: Checking if URL is a GitHub URL")
        parsed = urlparse(github_url)
        if parsed.netloc != "github.com":
            substep_logger.info(f"Non-GitHub URL detected: {github_url}")

            # 新增：先判断是否为 NuGet 包
            if isinstance(github_url, str) and github_url.startswith("https://www.nuget.org/"):
                nuget_result = None
                if name and version:
                    try:
                        exists = await check_if_nuget_package_exists(name, version)
                        if exists:
                            substep_logger.info(f"NuGet 包存在，调用 process_nuget_packages")
                            nuget_result = await process_nuget_packages(name, version)
                        else:
                            substep_logger.info(f"不是 NuGet 包或未找到对应版本：{name} {version}")
                    except Exception as e:
                        substep_logger.warning(f"NuGet API 调用失败: {e}")

                # 只要 license_type 不为 None 就认为成功并返回
                if nuget_result and nuget_result.get("license_type") is not None:
                    substep_logger.info(f"NuGet API 成功，返回 NuGet 结果")
                    return nuget_result

            # 注意：查找失败时不能回落到原始包 URL——那会把一个已知不是 GitHub 的
            # 地址送进 parse_github_url 并抛 ValueError，掩盖掉下面的 skipped 结果。
            resolved_github_url = await find_github_url_from_package_url(github_url, name)
            if resolved_github_url and urlparse(resolved_github_url).netloc != "github.com":
                # LLM 偶尔会返回非 GitHub 地址，同样按未找到处理
                substep_logger.warning(
                    f"LLM 返回的不是 GitHub 地址，按未找到处理: {resolved_github_url}"
                )
                resolved_github_url = None
            if not resolved_github_url:
                substep_logger.warning(f"Could not find GitHub URL for {github_url}")
                return {
                    "input_url": input_url,
                    "repo_url": None,
                    "input_version": version,
                    "resolved_version": None,
                    "used_default_branch": False,
                    "component_name": None,
                    "license_files": "",
                    "license_analysis": None,
                    "license_type": None,
                    "has_license_conflict": False,
                    "readme_license": None,
                    "license_file_license": None,
                    "copyright_notice": None,
                    "status": "skipped",
                    "license_determination_reason": "Not a GitHub repository and could not find corresponding GitHub URL"
                }
            github_url = resolved_github_url
            substep_logger.info(f"Found corresponding GitHub URL: {github_url}")

        # Step 2: Parse URL
        substep_logger.info("Step 2/15: Parsing GitHub URL")
        repo_url, sub_path, kind = parse_github_url(github_url)
        owner, repo = repo_url.split("/")[-2:]
        substep_logger.info(f"Parsed URL: owner={owner}, repo={repo}, kind={kind}, sub_path={sub_path}")

        # Step 3: Get repository info
        substep_logger.info("Step 3/15: Getting repository information")
        try:
            repo_info = await api.get_repo_info(owner, repo)
        except Exception as e:
            # 仅 404 时换名重试才有意义；限流/网络等错误换 name 重试同样会失败，
            # 只会浪费配额并制造误导性的二次 404（如 name 是模块路径时）
            status_code = _extract_status_code(e)
            candidates = _candidate_repo_names(name, exclude=repo) if status_code == 404 else []
            if status_code != 404:
                substep_logger.error(
                    f"Error getting repo_info for {owner}/{repo} (status={status_code}), "
                    f"not a 404, skipping repo=name fallback: {e}"
                )
            elif not candidates:
                substep_logger.error(f"No alternative repo name provided, cannot retry get_repo_info.")
            repo_info = None
            last_error = e
            for candidate in candidates:
                substep_logger.warning(
                    f"Error getting repo_info for {owner}/{repo}: 404, will try with repo={candidate} (from name={name})."
                )
                try:
                    repo_info = await api.get_repo_info(owner, candidate)
                    repo = candidate
                    substep_logger.info(f"Successfully got repo_info with repo={candidate}")
                    break
                except Exception as e2:
                    last_error = e2
            if repo_info is None:
                if candidates:
                    substep_logger.error(f"Failed to get repo_info with repo=name: {name}: {last_error}")
                reason = (
                    f"Failed to get repo_info for both {repo} and {name}"
                    if candidates else f"Failed to get repo_info for {repo}"
                )
                return {
                    "input_url": input_url,
                    "repo_url": repo_url,
                    "input_version": version,
                    "resolved_version": None,
                    "used_default_branch": False,
                    "component_name": None,
                    "license_files": "",
                    "license_analysis": None,
                    "license_type": None,
                    "has_license_conflict": False,
                    "readme_license": None,
                    "license_file_license": None,
                    "copyright_notice": None,
                    "status": "error",
                    "license_determination_reason": reason
                }
        if not font_mode and is_blank_value(name):
            name = None
        component_name = repo_info.get("name", repo)
        substep_logger.info(f"Retrieved component name: {component_name}")

        # Step 4: Resolve version
        substep_logger.info("Step 4/15: Resolving version")
        substep_logger.info(f"Resolving version for {owner}/{repo}, requested version: {version}")
        resolved_version, used_default_branch = await resolve_github_version(api, owner, repo, version, name)
        substep_logger.info(f"Resolved version: {resolved_version} (used_default_branch: {used_default_branch})")

        tree = []

        async def copyright_for(analysis, *, license_text=None, readme=None, directory="", path=""):
            if not font_mode:
                options = {}
                if copyright_scope.enabled():
                    options["target"] = name or component_name
                    options["license_path"] = path.removeprefix(directory + "/")
                    if license_text and same_scope and directory == scope and not readme:
                        readme = copyright_scope.readme_context(readme_content, license_text)
                return await construct_copyright_notice_async(
                    await get_github_last_update_time(api, owner, repo, resolved_version),
                    owner, repo, resolved_version, component_name, readme, license_text, **options
                )
            from core.font_copyright import embedded_notice, font_notice, github_fonts, referenced_notice

            notice = await font_notice(name, license_text=license_text, readme=readme)
            if not notice and tree and name:
                source = None
                if kind == Kind.FILE and directory == sub_path:
                    directory = directory.rpartition("/")[0]
                    if readme:
                        candidates = find_license_files_detailed(path_map, directory, license_keywords)
                        notice, source = await referenced_notice(
                            api, owner, repo, resolved_version, name, directory, readme, candidates
                        )
                if not notice:
                    links = github_fonts(owner, repo, resolved_version, directory, tree)
                    notice, source = await embedded_notice(name, links)
                if source and isinstance(analysis, dict):
                    analysis["copyright_source"] = source
            return notice

        # Step 5: Try to get license directly from GitHub API
        substep_logger.info("Step 5/15: Checking for license through GitHub API")
        license_info = None
        license_file_analysis = None
        license_url = ""
        license_content = ""
        # Preserve the repo-level LICENSE text loaded here so later steps that
        # reset `license_content` can still use it for copyright extraction.
        repo_license_content = ""
        try:
            if not (font_mode and sub_path):
                license_info = await api.get_license(owner, repo, ref=resolved_version)
            if license_info:
                substep_logger.info("Found license through GitHub API")
                url_logger.info("Found license through GitHub API")
                url_logger.info(f"License info: {json.dumps(license_info, indent=2)}")
                license_content = license_info.get("content", "")
                if license_content:
                    substep_logger.info("Analyzing license content")
                    # 解码Base64编码的内容
                    try:
                        import base64
                        # 检查content是否是Base64编码的
                        if license_info.get("encoding") == "base64":
                            license_content = base64.b64decode(license_content).decode('utf-8')
                            substep_logger.info("Successfully decoded Base64 license content")
                    except Exception as e:
                        substep_logger.warning(f"Failed to decode license content: {str(e)}")
                        # 如果解码失败，继续使用原始内容
                    license_url = license_info.get("_links", {}).get("html") or license_info.get("download_url", "")
                    repo_license_content = license_content
                    license_file_analysis = await analyze_license_content_async(license_content, license_url)
                    # Software must also check the README when the input omits a name.
                    # Keep the existing font fast path independent of project licensing.
                    if font_mode and license_file_analysis and license_file_analysis.get("licenses") and not sub_path and not name:
                        determination_reason = f"License determined via GitHub API and LLM analysis"
                        copyright_notice = await copyright_for(license_file_analysis, license_text=license_content)
                        return {
                            "input_url": input_url,
                            "repo_url": repo_url,
                            "input_version": version,
                            "resolved_version": resolved_version,
                            "used_default_branch": used_default_branch,
                            "component_name": component_name,
                            "license_type": license_file_analysis.get("spdx_expression") or (license_file_analysis["licenses"][0] if license_file_analysis["licenses"] else None),
                            "license_files": license_url,
                            "license_analysis": license_file_analysis,
                            "has_license_conflict": False,
                            "readme_license": None,
                            "license_file_license": license_file_analysis.get("spdx_expression") or (license_file_analysis["licenses"][0] if license_file_analysis and license_file_analysis["licenses"] else None),
                            "copyright_notice": copyright_notice,
                            "license_text": prepare_license_text(license_content),
                            "status": "success",
                            "license_determination_reason": determination_reason
                        }
        except Exception as e:
            substep_logger.warning(f"Error fetching license through GitHub API: {str(e)}")

        # Step 6: Search in repository tree (每次都执行)
        substep_logger.info("Step 6/15: Searching for license in repository tree")
        url_logger.info("Searching in tree for license and thirdparty info")

        have_repo_evidence = bool(license_file_analysis and license_file_analysis.get("licenses") and not sub_path)
        try:
            tree_response = await api.get_tree(owner, repo, resolved_version)
        except Exception as exc:
            if not have_repo_evidence or font_mode:
                raise
            substep_logger.warning("Tree unavailable, retaining GitHub license evidence: %s", exc)
            tree_response = {}
        tree = tree_response.get("tree", []) if isinstance(tree_response, dict) else []
        substep_logger.info(f"Retrieved tree with {len(tree)} items")

        # 查找 thirdparty 目录。URL 本身指向子目录时，组件只是仓库的一个包，
        # 仓库其他位置的 vendor/thirdparty 目录与它无关，只保留该子目录内部的。
        thirdparty_dirs = find_top_level_thirdparty_dirs(tree)
        if sub_path:
            thirdparty_dirs = [
                d for d in thirdparty_dirs
                if d == sub_path or d.startswith(sub_path + "/")
            ]

        if license_file_analysis is None:
            license_file_analysis = {}
        license_file_analysis["thirdparty_dirs"] = thirdparty_dirs
        substep_logger.info(f"found thirdparty_dirs at {thirdparty_dirs}")

        # Step 7: Save tree structure
        #substep_logger.info("Step 7/15: Saving tree structure")
        #await save_github_tree_to_file(repo_url, resolved_version, tree)

        # Find and analyze README（在所有情况下都处理README）
        readme_path = find_readme(tree, sub_path)
        if sub_path and not readme_path and not font_mode:
            substep_logger.info("No README found in subpath, checking repository root")
            readme_path = find_readme(tree, "")

        readme_content = None
        readme_license_analysis = None  # 初始化为None
        if readme_path:
            substep_logger.info(f"Found README at: {readme_path}")
            try:
                readme_content = await api.get_file_content(owner, repo, readme_path, resolved_version)
            except Exception as exc:
                if not have_repo_evidence or font_mode:
                    raise
                substep_logger.warning("README unavailable, retaining GitHub license evidence: %s", exc)
            if readme_content:
                substep_logger.info("Analyzing README content for license information")
                # 解码Base64编码的内容（如果需要的话）
                try:
                    # 检查是否是Base64编码的内容
                    if isinstance(readme_content, str) and len(readme_content) > 0:
                        # 尝试解码Base64，如果失败则使用原始内容
                        import base64
                        # 检查是否可能是Base64编码的内容
                        if len(readme_content) % 4 == 0 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=' for c in readme_content):
                            try:
                                readme_content = base64.b64decode(readme_content).decode('utf-8')
                            except Exception:
                                pass  # 如果解码失败，继续使用原始内容
                except Exception as e:
                    substep_logger.warning(f"Failed to decode README content: {str(e)}")
                    # 如果解码失败，继续使用原始内容
                # 构建README文件的GitHub URL
                readme_url = f"https://github.com/{owner}/{repo}/blob/{resolved_version}/{readme_path}"
                readme_license_analysis = await analyze_license_content_async(readme_content, readme_url)
                if readme_license_analysis is not None and "thirdparty_dirs" not in readme_license_analysis:
                    readme_license_analysis["thirdparty_dirs"] = thirdparty_dirs

        # Step 9: Search for license files
        substep_logger.info("Step 9/15: Searching for license files")
        path_map = {
            "tree": tree,
            "resolved_version": resolved_version,
            # Match font and British license names exactly, never substrings like "ofl".
            "exact_filenames": {"ofl.txt", "ufl.txt", "licence", "licence.txt", "licence.md"}
                               if "license" in license_keywords else (),
        }
        license_files_detailed = find_license_files_detailed(path_map, sub_path, license_keywords)
        if font_mode and sub_path:
            # Image and example licenses in child folders cannot outrank a family license.
            direct = [f for f in license_files_detailed if f["directory"] == sub_path]
            if direct:
                license_files_detailed = direct
        substep_logger.info(f"Found {len(license_files_detailed)} license files in subpath")

        # sub_path 多来自包管理器元数据（如 npm repository.directory），反映的是仓库
        # 当前布局；在解析出的历史版本 ref 下该路径可能不存在（包后来被移动/改名，
        # 如 aws-sdk-js-v3 的 packages/ → packages-internal/）。此时退回按组件名定位，
        # 而不是直接用仓库根 LICENSE。
        # A real directory without a recognized license does not imply a moved package.
        # Only relocate a software package when the complete tree proves the path absent.
        if (sub_path and not license_files_detailed and name and not font_mode
                and tree and not tree_response.get("truncated")
                and not any(item.get("path") == sub_path or item.get("path", "").startswith(sub_path + "/")
                            for item in tree)):
            substep_logger.info(
                f"No license files under sub_path '{sub_path}' at ref {resolved_version}; "
                f"falling back to component-name dir location"
            )
            sub_path = ""
            license_files_detailed = find_license_files_detailed(path_map, sub_path, license_keywords)
            # thirdparty_dirs 之前按失效的 sub_path 收窄过，恢复为全仓库顶层，
            # 后续 Step 9.5 命中组件目录时会重新收窄
            thirdparty_dirs = find_top_level_thirdparty_dirs(tree)

        chosen_dir = None
        # Step 9.5: For root-level URLs with a known component name, locate the subdir
        # whose license governs THIS component. Repos organize per-component licenses in
        # arbitrary ways (packages/<name>, packages/@scope/<name>, libs/<name>, ...), so we
        # let the LLM match the component name against the candidate subdirs semantically
        # instead of relying on an exact "last path segment == name" rule. Guardrails: only
        # runs for root-level URLs with a name, the LLM may decline (→ fall back to root),
        # and its choice is validated against the real candidate dirs (no hallucinated paths).
        if not sub_path and name:
            # Gather every license file across the whole tree, then keep the subdir ones as
            # candidates (root-level matches were already collected in Step 9).
            all_license_files = find_license_files_detailed(
                path_map, "", license_keywords, include_all_dirs=True
            )
            root_paths = {f["path"] for f in license_files_detailed}
            dir_to_files: Dict[str, List[Dict[str, str]]] = {}
            for f in all_license_files:
                if f["directory"] and f["path"] not in root_paths:
                    dir_to_files.setdefault(f["directory"], []).append(f)

            if dir_to_files:
                candidate_dirs = [
                    {"directory": d, "filenames": [f["filename"] for f in files]}
                    for d, files in dir_to_files.items()
                ]
                if USE_LLM:
                    chosen_dir = await locate_component_license_dir(
                        name, version, candidate_dirs, font_mode=font_mode
                    )
                else:
                    # No LLM available: fall back to the high-precision exact-match heuristic
                    # (directory's last segment equals the component name).
                    name_lower = name.lower()
                    for d in dir_to_files:
                        if d.split("/")[-1].lower() == name_lower:
                            chosen_dir = d
                            break

                if chosen_dir:
                    substep_logger.info(f"Step 9.5: Component license dir located: {chosen_dir}")
                    # The subdir license governs THIS component — use it instead of the
                    # root-level files. Keeping root files in the list would let the
                    # priority selector (which prefers root licenses) pick them again.
                    # If fetching/analyzing the subdir file later fails, Step 13 still
                    # falls back to the repo-level license captured in Step 5.
                    license_files_detailed = list(dir_to_files[chosen_dir])
                    substep_logger.info(f"After component-license-dir search: {len(license_files_detailed)} license files total")
                    # The component is just this subdir, not the whole repo — vendor/
                    # thirdparty dirs elsewhere in the repo belong to other packages.
                    # Re-scope to dirs inside the component dir and overwrite the
                    # values already stamped onto the earlier analysis dicts.
                    thirdparty_dirs = [
                        d for d in thirdparty_dirs
                        if d == chosen_dir or d.startswith(chosen_dir + "/")
                    ]
                    license_file_analysis["thirdparty_dirs"] = thirdparty_dirs
                    if readme_license_analysis is not None:
                        readme_license_analysis["thirdparty_dirs"] = thirdparty_dirs
                    substep_logger.info(f"Scoped thirdparty_dirs to component dir: {thirdparty_dirs}")
                else:
                    substep_logger.info("Step 9.5: No subdir matched this component; using root/repo-level license")

        # Step 10: Only the README for this exact component may join license files.
        substep_logger.info("Step 10/15: Getting license content for copyright analysis")
        license_content = None
        readme_expression = (readme_license_analysis or {}).get("spdx_expression") or None
        scope = (chosen_dir or sub_path or "").rstrip("/")
        same_scope = (not font_mode and readme_path and readme_path.rpartition("/")[0] == scope)
        declaration = project_declaration(readme_license_analysis) if same_scope else None
        # Before the README check, unnamed root inputs returned the API file directly.
        # Preserve that evidence when the README gives no project-level alternatives.
        keep_api_file = have_repo_evidence and not name and not declaration
        if license_files_detailed and not keep_api_file:
            selected_files = []
            if declaration and USE_LLM:
                selected_files = await select_project_files(
                    license_files_detailed, scope, declaration, readme_license_analysis,
                    PROMPTS["github_project_license_selector"],
                )
            if not selected_files and not (declaration and have_repo_evidence and not scope):
                primary = await select_primary_license_file(license_files_detailed, font_mode=font_mode)
                selected_files = [primary] if primary else []

            evidence = []
            for selected in selected_files:
                path = selected["path"]
                substep_logger.info("Selected primary license file: %s", path)
                url = selected["url"] or f"{repo_url}/blob/{resolved_version}/{path}"
                try:
                    content = await api.get_file_content(owner, repo, path, resolved_version)
                    if not content:
                        continue
                    # Reuse Step 5 only for identical text from the very same file.
                    if (license_info and license_file_analysis.get("licenses")
                            and content == repo_license_content
                            and (license_info.get("path") == path or license_url == url)):
                        analysis = dict(license_file_analysis, source_url=url)
                        substep_logger.info("Reused Step 5 analysis of the same LICENSE file")
                    else:
                        analysis = await analyze_license_content_async(content, url)
                    if analysis and analysis.get("licenses"):
                        evidence.append(FileEvidence(path, url, content, analysis))
                except Exception as exc:
                    if not declaration:
                        raise
                    substep_logger.warning("Could not verify license file %s: %s", path, exc)

            if evidence:
                primary = evidence[0]
                if declaration:
                    # Prefer the existing project file if the other evidence is partial.
                    api_path = license_info.get("path") if have_repo_evidence and not scope else None
                    primary = next((item for item in evidence if item.path == api_path), None)
                    if not primary:
                        primary = next((item for item in evidence if item.expression in declaration.terms), evidence[0])
                license_content = primary.content
                expression = primary.expression
                evidence_url = primary.url
                analysis = dict(primary.analysis, thirdparty_dirs=thirdparty_dirs)
                selected_dir, _, filename = primary.path.rpartition("/")
                determination_reason = f"Found license files in {selected_dir or sub_path or 'root'}, selected primary: {filename}"
                conflict = bool(same_scope and licenses_disagree(readme_expression, expression))

                if declaration:
                    verified = verified_project_analysis(
                        declaration, readme_license_analysis, readme_url, readme_content, evidence
                    )
                    if verified:
                        analysis = dict(verified, thirdparty_dirs=thirdparty_dirs)
                        expression = declaration.expression
                        evidence_url = analysis["source_url"]
                        license_content = "\n\n".join(item.content for item in evidence)
                        paths = ", ".join(item.path for item in evidence)
                        determination_reason = f"README declares {expression}. Verified at {resolved_version} against {paths}."
                        conflict = False
                    elif expression != declaration.expression:
                        conflict = True
                        determination_reason += f". Incomplete or conflicting evidence for README declaration: {readme_expression}"
                elif conflict:
                    determination_reason += f". Conflicting README declaration: {readme_expression}"

                copyright_notice = await copyright_for(
                    analysis, license_text=primary.content, directory=scope, path=primary.path,
                )
                return {
                    "input_url": input_url,
                    "repo_url": repo_url,
                    "input_version": version,
                    "resolved_version": resolved_version,
                    "used_default_branch": used_default_branch,
                    "component_name": component_name,
                    "license_files": evidence_url,
                    "license_analysis": analysis,
                    "license_type": expression,
                    "has_license_conflict": conflict,
                    "readme_license": readme_expression,
                    "license_file_license": expression,
                    "copyright_notice": copyright_notice,
                    "license_text": prepare_license_text(license_content),
                    "status": "success",
                    "license_determination_reason": determination_reason
                }

        # Step 13: Try repo-level license
        # Prefer the LLM analysis of the repo-level LICENSE file (captured in
        # step 5) over GitHub's auto-detected spdx_id, which returns
        # NOASSERTION for licenses with non-standard preambles (e.g. PyTorch's
        # BSD-3-Clause with copyright headers).
        substep_logger.info("Step 13/15: Trying repo-level license")
        llm_license = None
        if license_file_analysis and license_file_analysis.get("licenses"):
            llm_license = (
                license_file_analysis.get("spdx_expression")
                or license_file_analysis["licenses"][0]
            )
        github_spdx = license_info.get("license", {}).get("spdx_id") if license_info else None
        if github_spdx and github_spdx.strip().upper() == "NOASSERTION":
            github_spdx = None
        resolved_repo_license = llm_license or github_spdx
        if resolved_repo_license:
            if llm_license:
                determination_reason = f"License determined via LLM analysis of repo-level LICENSE: {llm_license}"
            else:
                determination_reason = f"License determined via GitHub API: {resolved_repo_license}"
            conflict = bool(same_scope and not scope and (
                licenses_disagree(readme_expression, resolved_repo_license)
                or (declaration and declaration.expression != resolved_repo_license)
            ))
            if conflict:
                determination_reason += f". Incomplete or conflicting evidence for README declaration: {readme_expression}"
            copyright_notice = await copyright_for(license_file_analysis, license_text=repo_license_content or license_content)
            return {
                "input_url": input_url,
                "repo_url": repo_url,
                "input_version": version,
                "resolved_version": resolved_version,
                "used_default_branch": used_default_branch,
                "component_name": component_name,
                "license_type": resolved_repo_license,
                "license_files": license_url,
                "license_analysis": license_file_analysis,
                "has_license_conflict": conflict,
                "readme_license": readme_license_analysis.get("spdx_expression") if readme_license_analysis is not None and readme_license_analysis.get("spdx_expression") else None,
                "license_file_license": resolved_repo_license,
                "copyright_notice": copyright_notice,
                "license_text": prepare_license_text(repo_license_content or license_content),
                "status": "success",
                "license_determination_reason": determination_reason
            }

        # Step 14: Search entire repo
        substep_logger.info("Step 14/15: Searching entire repository for licenses")
        if not license_files_detailed and not (font_mode and sub_path):
            license_files_detailed = find_license_files_detailed(path_map, "", license_keywords)
            substep_logger.info(f"Found {len(license_files_detailed)} license files in entire repository")

            if license_files_detailed:
                # 使用LLM选择主要的license文件
                selected_license_file = await select_primary_license_file(license_files_detailed, font_mode=font_mode)
                
                if selected_license_file:
                    substep_logger.info(f"Selected primary license file: {selected_license_file['path']}")
                    determination_reason = f"Found license files in repository root, selected primary: {selected_license_file['filename']}"
                    license_file_analysis = None
                    license_content = await api.get_file_content(owner, repo, selected_license_file['path'], resolved_version)
                    if license_content:
                        # 解码Base64编码的内容（如果需要的话）
                        try:
                            # 检查是否是Base64编码的内容
                            if isinstance(license_content, str) and len(license_content) > 0:
                                # 尝试解码Base64，如果失败则使用原始内容
                                import base64
                                # 检查是否可能是Base64编码的内容
                                if len(license_content) % 4 == 0 and all(c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=' for c in license_content):
                                    try:
                                        license_content = base64.b64decode(license_content).decode('utf-8')
                                    except Exception:
                                        pass  # 如果解码失败，继续使用原始内容
                        except Exception as e:
                            substep_logger.warning(f"Failed to decode license content: {str(e)}")
                            # 如果解码失败，继续使用原始内容
                        license_file_analysis = await analyze_license_content_async(license_content, selected_license_file['url'])
                        
                    if license_file_analysis is not None and "thirdparty_dirs" not in license_file_analysis:
                        license_file_analysis["thirdparty_dirs"] = thirdparty_dirs
                        
                    if license_file_analysis and license_file_analysis.get("licenses"):
                        copyright_notice = await copyright_for(license_file_analysis, license_text=license_content)
                        return {
                            "input_url": input_url,
                            "repo_url": repo_url,
                            "input_version": version,
                            "resolved_version": resolved_version,
                            "used_default_branch": used_default_branch,
                            "component_name": component_name,
                            "license_files": selected_license_file['url'],  # 返回选中的主要license文件URL
                            "license_analysis": license_file_analysis,
                            "license_type": license_file_analysis.get("spdx_expression") or (license_file_analysis["licenses"][0] if license_file_analysis and license_file_analysis["licenses"] else None),
                            "has_license_conflict": False,
                            "readme_license": readme_license_analysis.get("spdx_expression") if readme_license_analysis is not None and readme_license_analysis.get("spdx_expression") else None,
                            "license_file_license": license_file_analysis.get("spdx_expression") or (license_file_analysis["licenses"][0] if license_file_analysis and license_file_analysis["licenses"] else None),
                            "copyright_notice": copyright_notice,
                            "license_text": prepare_license_text(license_content),
                            "status": "success",
                            "license_determination_reason": determination_reason
                        }

        # 如果在README中找到了许可证信息，并且之前没有通过其他方式找到主要许可证，则使用README中的信息
        if readme_license_analysis and readme_license_analysis.get("licenses") and not license_file_analysis:
            determination_reason = f"Found license info in README: {readme_license_analysis['licenses']}"
            readme_url = f"https://github.com/{owner}/{repo}/blob/{resolved_version}/{readme_path}"
            copyright_notice = await copyright_for(readme_license_analysis, readme=readme_content, directory=scope)
            return {
                "input_url": input_url,
                "repo_url": repo_url,
                "input_version": version,
                "resolved_version": resolved_version,
                "used_default_branch": used_default_branch,
                "component_name": component_name,
                "license_files": readme_url,
                "license_analysis": readme_license_analysis,
                "license_type": readme_license_analysis.get("spdx_expression") or (readme_license_analysis["licenses"][0] if readme_license_analysis["licenses"] else None),
                "has_license_conflict": False,
                "readme_license": readme_license_analysis.get("spdx_expression") if readme_license_analysis is not None and readme_license_analysis.get("spdx_expression") else None,
                "license_file_license": readme_license_analysis["licenses"][0] if readme_license_analysis and readme_license_analysis.get("licenses") else None,  # 从README中获取的许可证
                "copyright_notice": copyright_notice,
                "status": "success",
                "license_determination_reason": determination_reason
            }

        # 如果所有方法都没有找到许可证信息，则返回README分析结果（如果有的话）
        determination_reason = "No license files found in repository"
        readme_url = ""
        if readme_path:
            readme_url = f"https://github.com/{owner}/{repo}/blob/{resolved_version}/{readme_path}"
        license_files_value = ""
        if readme_license_analysis and readme_license_analysis.get("licenses"):
            license_files_value = readme_url
            determination_reason = f"Found license info in README: {readme_license_analysis['licenses']}"
        if readme_license_analysis is not None and "thirdparty_dirs" not in readme_license_analysis:
            readme_license_analysis["thirdparty_dirs"] = thirdparty_dirs
        copyright_notice = await copyright_for(readme_license_analysis, readme=readme_content, directory=scope)
        return {
            "input_url": github_url,
            "repo_url": github_url,
            "input_version": version,
            "resolved_version": resolved_version,
            "used_default_branch": used_default_branch,
            "component_name": component_name,
            "license_files": license_files_value,
            "license_analysis": readme_license_analysis,
            "license_type": readme_expression or ((readme_license_analysis or {}).get("licenses") or [None])[0],
            "has_license_conflict": False,
            "readme_license": readme_license_analysis.get("spdx_expression") if readme_license_analysis is not None and readme_license_analysis.get("spdx_expression") else None,
            "license_file_license": readme_license_analysis["licenses"][0] if readme_license_analysis and readme_license_analysis.get("licenses") else None,  # 从README中获取的许可证
            "copyright_notice": copyright_notice,
            "status": "success",
            "license_determination_reason": determination_reason
        }

    except Exception as e:
        error_msg = str(e)
        substep_logger.error(f"Error processing repository {github_url}: {error_msg}", exc_info=True)
        return {
            "input_url": github_url,
            "repo_url": github_url,
            "input_version": version,
            "resolved_version": None,
            "used_default_branch": False,
            "component_name": None,
            "error": error_msg,
            "status": "error",
            "license_determination_reason": f"Error: {error_msg}"
        }

def deduplicate_license_files(license_files: List[str], owner: str, repo: str, resolved_version: str) -> List[str]:
    normalized = set()
    result = []
    for license_file in license_files:
        # 如果已经是 GitHub web 路径，直接加入
        if license_file.startswith("https://github.com/"):
            norm_key = license_file
            web_url = license_file
        elif license_file.startswith("https://raw.githubusercontent.com"):
            parts = license_file.replace("https://raw.githubusercontent.com/", "").split("/")
            if len(parts) >= 4:
                owner_, repo_, ref, *path_parts = parts
                path = "/".join(path_parts)
                norm_key = (owner_, repo_, path)
                web_url = f"https://github.com/{owner_}/{repo_}/blob/{ref}/{path}"
            else:
                norm_key = license_file
                web_url = license_file
        else:
            norm_key = (owner, repo, license_file.replace("\\", "/"))
            web_url = f"https://github.com/{owner}/{repo}/blob/{resolved_version}/{license_file}"
        if norm_key not in normalized:
            normalized.add(norm_key)
            result.append(web_url)
    return result

# async def find_github_url_from_package_url(package_url: str, name: Optional[str] = None) -> Optional[str]:
#     """
#     异步：根据 package_url 和 name，调用 LLM 查找 GitHub 仓库链接
#     """
#     if not USE_LLM:
#         logger.info("LLM is disabled, skipping GitHub URL lookup")
#         return None

#     try:
#         prompt = PROMPTS["github_url_finder"].format(package_url=package_url, name=name or "")
#         llm_logger.info("GitHub URL Lookup Request:")
#         llm_logger.info(f"Prompt: {prompt}")

#         model = genai.GenerativeModel(GEMINI_CONFIG["model"])
#         response = await model.generate_content(prompt)  # 异步调用

#         llm_logger.info("GitHub URL Lookup Response:")
#         llm_logger.info(f"Response: {response.text}")

#         if response.text:
#             json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
#             if json_match:
#                 result = json.loads(json_match.group())
#                 github_url = result.get("github_url")
#                 confidence = result.get("confidence", 0.0)
#                 llm_logger.info(f"Found GitHub URL: {github_url} with confidence {confidence}")
#                 if github_url and confidence >= 0.7:
#                     return github_url
#                 else:
#                     llm_logger.info(f"No confident GitHub URL match found (confidence: {confidence})")
#             else:
#                 llm_logger.warning("No JSON found in GitHub URL lookup response")
#     except Exception as e:
#         llm_logger.error(f"Failed to find GitHub URL: {str(e)}", exc_info=True)
#     return None




async def find_github_url_from_package_url(package_url: str, name: Optional[str] = None) -> Optional[str]:
    """
    使用 LLM 提供商，根据 package_url 和 name 异步查找 GitHub 仓库链接
    """
    if not USE_LLM:
        logger.info("LLM is disabled, skipping GitHub URL lookup")
        return None

    prompt = PROMPTS["github_url_finder"].format(package_url=package_url, name=name or "")
    llm_logger.info("GitHub URL Lookup Request:")
    llm_logger.info(f"Prompt: {prompt}")

    if platform.system() == "Windows":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        response = await complete_async("github_url_finder", prompt)
        llm_logger.info("GitHub URL Lookup Response:")
        llm_logger.info(f"Response: {response}")

        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                github_url = result.get("github_url")
                confidence = result.get("confidence", 0.0)
                if github_url and confidence >= 0.7:
                    llm_logger.info(f"Found GitHub URL: {github_url} with confidence {confidence}")
                    return github_url
                if github_url:
                    llm_logger.info(f"No confident GitHub URL match found: {github_url} (confidence: {confidence})")
                else:
                    # 模型明确表示找不到对应仓库，此时 confidence 与结论无关
                    llm_logger.info(f"LLM 未找到对应的 GitHub 仓库: {package_url}")
            else:
                llm_logger.warning("No JSON found in GitHub URL lookup response")
    except Exception as e:
        llm_logger.error(f"Failed to find GitHub URL: {str(e)}", exc_info=True)
    return None
