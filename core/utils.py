from typing import Any, Dict, List, NamedTuple, Optional, Set
from . import copyright_scope
from .config import LLM_CONFIG, THIRD_PARTY_KEYWORDS
from .llm_service import complete_sync, complete_async
from dotenv import load_dotenv
import yaml
import os
import logging
import re
import json
import pandas as pd


INPUT_METADATA_FIELDS = ("package_manager", "serial_number")


def read_input_excel(path) -> pd.DataFrame:
    """保留原有输入列解析方式，新增标识字段按文本读取。"""
    with pd.ExcelFile(path) as workbook:
        df = pd.read_excel(workbook)
        fields = [field for field in INPUT_METADATA_FIELDS if field in df.columns]
        if fields:
            metadata = pd.read_excel(
                workbook, usecols=fields, dtype=str, keep_default_na=False
            )
            for field in fields:
                df[field] = metadata[field]
    return df


def get_input_metadata(row) -> Dict[str, Optional[str]]:
    """按原始输入行透传可选字段，缺失值统一留空。"""
    metadata = {}
    for field in INPUT_METADATA_FIELDS:
        value = row.get(field)
        metadata[field] = None if pd.isna(value) else str(value)
    return metadata





load_dotenv()
USE_LLM = os.getenv("USE_LLM", "true").lower() == "true"
with open("prompts.yaml", "r", encoding="utf-8") as f:
    PROMPTS = yaml.safe_load(f)
logger = logging.getLogger('main')
def is_sha_version(version: str) -> bool:
    """
    判断字符串是否为Git提交SHA（7~40位十六进制，无点号）。
    避免误判如'1.2.3'、'202406'等常规版本号。
    """
    if not isinstance(version, str):
        return False
    v = version.strip()
    # 只允许全十六进制且长度7~40且不包含点号
    return (
        7 <= len(v) <= 40 and
        '.' not in v and
        v.lower() == v and  # git sha 通常为小写
        all(c in '0123456789abcdef' for c in v)
    )


def version_to_tuple(version: str) -> Optional[tuple]:
    """
    将「纯数字分段」的版本号转成数值元组，用于补零等价比较（"1.0" -> (1, 0)）。
    含非纯数字分段（rc/dev/x/带后缀等）或为空时返回 None，表示不参与数值等价匹配。
    """
    if not isinstance(version, str):
        return None
    parts = []
    for p in version.strip().lower().lstrip("v").split("."):
        if p.isdigit():
            parts.append(int(p))
        else:
            return None
    return tuple(parts) if parts else None


def find_matching_version(requested: str, candidates: List[str]) -> Optional[str]:
    """
    在候选版本里找与 requested「数值等价」的那个（补零后元组相等，"1.0" == "1.0.0"）。

    先精确匹配（忽略大小写与前导 'v'），再做补零数值等价匹配；都不中返回 None。
    只对纯数字版本生效，rc/dev/x 等非纯净 release 不会被误配。候选里靠前者优先。
    """
    if not requested:
        return None
    req_norm = requested.strip().lower().lstrip("v")
    for cand in candidates:
        if isinstance(cand, str) and cand.strip().lower().lstrip("v") == req_norm:
            return cand
    req_tuple = version_to_tuple(requested)
    if req_tuple is None:
        return None
    for cand in candidates:
        cand_tuple = version_to_tuple(cand)
        if cand_tuple is None:
            continue
        n = max(len(req_tuple), len(cand_tuple))
        if req_tuple + (0,) * (n - len(req_tuple)) == cand_tuple + (0,) * (n - len(cand_tuple)):
            return cand
    return None


def find_readme(tree_items: List[Dict], sub_path: Optional[str] = None) -> Optional[str]:
    """
    Finds README file in the repository tree.

    This function:
    - Searches for common README file patterns
    - Restricts an explicit scope to that directory or file
    - Handles different README naming conventions
    - Supports case-insensitive matching

    Args:
        tree_items (List[Dict]): Repository tree structure
        sub_path: "" searches the root. None keeps recursive archive lookup.

    Returns:
        Optional[str]: Path to README file if found, None otherwise
            Example: "docs/README.md"
    """
    readme_patterns = ["readme", "read.me"]
    base_path = (sub_path or "").rstrip("/")

    for item in tree_items:
        if item.get("type") != "blob":
            continue

        path = item.get("path", "")
        if not path:
            continue

        if sub_path is not None and path != base_path and path.rpartition("/")[0] != base_path:
            continue

        name = path.lower().split("/")[-1]
        if any(pattern in name for pattern in readme_patterns):
            return path

    return None


def analyze_license_content(content: str, source_url: Optional[str] = None) -> Dict[str, Any]:
    """
    Analyzes license content using the Gemini LLM.

    This function:
    - Uses Gemini API for license analysis
    - Detects license type and version
    - Identifies dual licensing
    - Finds third-party license references
    - Provides confidence scores

    Args:
        content (str): License content to analyze
            Can be:
            - Full license text
            - License file content
            - README license section

    Returns:
        Dict[str, Any]: Analysis results including:
            - licenses: List of detected licenses (SPDX identifiers)
            - is_dual_licensed: Whether multiple licenses are present
            - dual_license_relationship: How licenses relate (AND/OR)
            - has_third_party_licenses: Whether third-party licenses are mentioned
            - third_party_license_location: Where to find third-party licenses
            - license_relationship: How main and third-party licenses relate
            - confidence: Analysis confidence score (0.0-1.0)
    """
    if not USE_LLM or not content or not content.strip():
        
        logger.info("LLM license analysis disabled or input empty; returning empty analysis")
        return {
            "licenses": [],
            "is_dual_licensed": False,
            "dual_license_relationship": "none",
            "license_relationship": "none",
            "confidence": 0.0,
            "third_party_license_location": None,
            "source_url": source_url
        }

    try:
        prompt = PROMPTS["license_analysis"].format(content=content)

        # Generate content using the LLM provider
        llm_logger = logging.getLogger('llm_interaction')
        llm_logger.info("License Analysis Request:")
        llm_logger.info(f"Prompt: {prompt}")
        response = complete_sync("license_analysis", prompt, context={"content": content})
        llm_logger.info(f"License Analysis Response:{response}")

        # Parse the response text into a dictionary
        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                # Convert main_licenses to licenses for consistency
                if "main_licenses" in result:
                    result["licenses"] = result.pop("main_licenses")
                # 添加source_url字段
                result["source_url"] = source_url
                return result
            else:
                logger.warning("No JSON found in license analysis response")
                return {
                    "licenses": [],
                    "is_dual_licensed": False,
                    "dual_license_relationship": "none",
                    "license_relationship": "none",
                    "confidence": 0.0,
                    "third_party_license_location": None,
                    "source_url": source_url
                }
    except Exception as e:
        logger.error(f"Failed to analyze license content: {str(e)}", exc_info=True)
        return {
            "licenses": [],
            "is_dual_licensed": False,
            "dual_license_relationship": "none",
            "license_relationship": "none",
            "confidence": 0.0,
            "third_party_license_location": None,
            "source_url": source_url
        }


async def analyze_license_content_async(content: str, source_url: Optional[str] = None) -> Dict[str, Any]:
    if not USE_LLM or not content or not content.strip():
        logger.info("LLM license analysis disabled or input empty; returning empty analysis")
        return {
            "licenses": [],
            "is_dual_licensed": False,
            "dual_license_relationship": "none",
            "license_relationship": "none",
            "confidence": 0.0,
            "third_party_license_location": None,
            "source_url": source_url
        }
    try:
        prompt = PROMPTS["license_analysis"].format(content=content)
        llm_logger = logging.getLogger('llm_interaction')
        llm_logger.info("License Analysis Request:")
        llm_logger.info(f"Prompt: {prompt}")
        response = await complete_async("license_analysis", prompt, context={"content": content})
        llm_logger.info(f"License Analysis Response:{response}")
        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                if "main_licenses" in result:
                    result["licenses"] = result.pop("main_licenses")
                # 添加source_url字段
                result["source_url"] = source_url
                return result
            else:
                logger.warning("No JSON found in license analysis response")
                return {
                    "licenses": [],
                    "is_dual_licensed": False,
                    "dual_license_relationship": "none",
                    "license_relationship": "none",
                    "confidence": 0.0,
                    "third_party_license_location": None,
                    "source_url": source_url
                }
    except Exception as e:
        logger.error(f"Failed to analyze license content: {str(e)}", exc_info=True)
        return {
            "licenses": [],
            "is_dual_licensed": False,
            "dual_license_relationship": "none",
            "license_relationship": "none",
            "confidence": 0.0,
            "third_party_license_location": None,
            "source_url": source_url
        }


# Excel (openpyxl) 不允许写入的控制字符
_EXCEL_ILLEGAL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
# Excel 单元格上限 32767 字符，留出截断标记的余量
_LICENSE_TEXT_MAX_CHARS = 32000


def prepare_license_text(content: Any) -> Optional[str]:
    """
    清理 license 原文用于表格输出：
    - 去除 Excel 不允许的控制字符（否则 openpyxl 写入会报错）
    - 超过单元格上限时截断并追加标记
    """
    if not content or not isinstance(content, str):
        return None
    cleaned = _EXCEL_ILLEGAL_CHARS_RE.sub("", content)
    if len(cleaned) > _LICENSE_TEXT_MAX_CHARS:
        cleaned = cleaned[:_LICENSE_TEXT_MAX_CHARS] + "\n...[TRUNCATED]"
    return cleaned or None


def find_license_files(path_map: Dict[str, Any], sub_path: str, keywords: List[str]) -> List[str]:
    """
    Finds license files in a repository tree.

    This function:
    - Searches for files matching license keywords
    - Handles different license file naming conventions
    - Converts API URLs to web URLs
    - Supports searching in specific subpaths
    - Logs search process and results

    Args:
        path_map (Dict[str, Any]): Repository tree structure
            Must contain:
            - tree: List of file/directory items
            - resolved_version: Version being analyzed
        sub_path (str): Subpath to search in
        keywords (List[str]): Keywords to match against filenames
            Common keywords: ['license', 'licenses', 'copying', 'notice']

    Returns:
        List[str]: List of URLs to license files
            Each URL is a GitHub web interface URL
    """
    logger.info(f"Searching for license files in {sub_path or 'root'} with keywords: {keywords}")
    url_logger = logging.getLogger('url_construction')
    url_logger.info(f"Starting license file search in {sub_path or 'root'}")
    url_logger.info(f"Search keywords: {keywords}")
    results = []
    base_path = sub_path.rstrip("/")

    # Ensure path_map is a dictionary and has a tree key
    if not isinstance(path_map, dict) or "tree" not in path_map:
        logger.warning(f"Invalid path map format: {path_map}")
        url_logger.error(f"Invalid path map format: {path_map}")
        return results

    # Ensure tree is a list
    tree_items = path_map.get("tree", [])
    if not isinstance(tree_items, list):
        logger.warning(f"Tree is not a list: {tree_items}")
        url_logger.error(f"Tree is not a list: {tree_items}")
        return results

    # Get the resolved version from the path_map
    resolved_version = path_map.get("resolved_version", "main")
    logger.info(f"Using resolved version for URL construction: {resolved_version}")
    url_logger.info(f"Using resolved version: {resolved_version}")

    url_logger.info(f"Processing {len(tree_items)} tree items")

    # Log all paths for debugging
    url_logger.info("All paths in tree:")
    for item in tree_items:
        if isinstance(item, dict):
            path = item.get("path", "")
            type_ = item.get("type", "")
            #url_logger.info(f"Path: {path}, Type: {type_}")

    for item in tree_items:
        # Ensure item is a dictionary
        if not isinstance(item, dict):
            logger.warning(f"Invalid tree item format: {item}")
            url_logger.error(f"Invalid tree item format: {item}")
            continue

        if item.get("type") != "blob":
            continue

        path = item.get("path", "")
        if not path:
            continue

        if base_path and not path.startswith(base_path):
            url_logger.debug(f"Skipping path {path} - not in base path {base_path}")
            continue

        name = path.lower().split("/")[-1]
        url_logger.debug(f"Checking file: {name}")

        if any(keyword in name for keyword in keywords):
            logger.debug(f"Found license file: {path}")
            url_logger.info(f"Found license file: {path}")
            url_logger.info(f"Matching keyword found in: {name}")

            # Convert GitHub API URL to GitHub web interface URL
            api_url = item.get("url", "")
            if api_url:
                try:
                    url_logger.info("Processing API URL: " + api_url)

                    # Get the repository info from the API URL
                    if "/repos/" not in api_url:
                        url_logger.error(f"Invalid API URL format (no /repos/): {api_url}")
                        continue

                    repo_parts = api_url.split("/repos/")[1].split("/")
                    if len(repo_parts) < 2:
                        url_logger.error(f"Invalid API URL format (insufficient parts): {api_url}")
                        continue

                    owner = repo_parts[0]
                    repo = repo_parts[1]

                    # Use the full path for the URL construction
                    file_path = path

                    # Log URL construction components
                    url_logger.info("URL Construction Components:")
                    url_logger.info(f"Original path: {path}")
                    url_logger.info(f"API URL: {api_url}")
                    url_logger.info(f"Owner: {owner}")
                    url_logger.info(f"Repo: {repo}")
                    url_logger.info(f"Resolved version: {resolved_version}")
                    url_logger.info(f"File path: {file_path}")

                    # Construct the GitHub web interface URL
                    web_url = f"https://github.com/{owner}/{repo}/blob/{resolved_version}/{file_path}"
                    url_logger.info(f"Constructed URL: {web_url}")

                    results.append(web_url)
                    logger.debug(f"Converted API URL to web URL: {web_url}")
                except Exception as e:
                    error_msg = f"Failed to convert API URL to web URL: {str(e)}"
                    logger.warning(error_msg)
                    url_logger.error(error_msg)
                    url_logger.error(f"API URL that caused error: {api_url}")
                    results.append(api_url)  # Fallback to original URL if conversion fails

    url_logger.info(f"Found {len(results)} license files")
    url_logger.info(f"Final results: {results}")
    logger.info(f"Found {len(results)} license files")
    return results


def find_license_files_detailed(path_map: Dict[str, Any], sub_path: str, keywords: List[str], include_all_dirs: bool = False) -> List[Dict[str, str]]:
    """
    Finds license files in a repository tree and returns detailed information.

    This function:
    - Searches for files matching license keywords
    - Returns detailed information including path, filename, and URL
    - Supports searching in specific subpaths
    - Logs search process and results

    Args:
        path_map (Dict[str, Any]): Repository tree structure
            Must contain:
            - tree: List of file/directory items
            - resolved_version: Version being analyzed
        sub_path (str): Subpath to search in
        keywords (List[str]): Keywords to match against filenames

    Returns:
        List[Dict[str, str]]: List of license file information, each containing:
            - path: Full path in repository
            - filename: Just the filename
            - url: GitHub web interface URL
            - directory: Directory containing the file
    """
    logger.info(f"Searching for license files (detailed) in {sub_path or 'root'} with keywords: {keywords}")
    url_logger = logging.getLogger('url_construction')
    results = []
    base_path = sub_path.rstrip("/")

    # Ensure path_map is a dictionary and has a tree key
    if not isinstance(path_map, dict) or "tree" not in path_map:
        logger.warning(f"Invalid path map format: {path_map}")
        return results

    exact_filenames = path_map.get("exact_filenames", ())

    # Ensure tree is a list
    tree_items = path_map.get("tree", [])
    if not isinstance(tree_items, list):
        logger.warning(f"Tree is not a list: {tree_items}")
        return results

    # Get the resolved version from the path_map
    resolved_version = path_map.get("resolved_version", "main")
    logger.info(f"Using resolved version for URL construction: {resolved_version}")

    for item in tree_items:
        # Ensure item is a dictionary
        if not isinstance(item, dict):
            continue

        if item.get("type") != "blob":
            continue

        path = item.get("path", "")
        if not path:
            continue

        if base_path:
            if not (path == base_path or path.startswith(base_path + "/")):
                continue
        elif not include_all_dirs:
            # Root-level search: only include files at root or in allowed top-level dirs
            _ALLOWED_TOP_DIRS = {"license", "licenses", "doc", "docs"}
            top_dir = path.split("/")[0] if "/" in path else ""
            if top_dir and top_dir.lower() not in _ALLOWED_TOP_DIRS:
                continue

        name = path.lower().split("/")[-1]

        if name in exact_filenames or any(keyword in name for keyword in keywords):
            logger.debug(f"Found license file: {path}")

            # Convert GitHub API URL to GitHub web interface URL
            api_url = item.get("url", "")
            web_url = ""
            if api_url:
                try:
                    # Get the repository info from the API URL
                    if "/repos/" in api_url:
                        repo_parts = api_url.split("/repos/")[1].split("/")
                        if len(repo_parts) >= 2:
                            owner = repo_parts[0]
                            repo = repo_parts[1]
                            web_url = f"https://github.com/{owner}/{repo}/blob/{resolved_version}/{path}"
                except Exception as e:
                    logger.warning(f"Failed to convert API URL to web URL: {str(e)}")
                    web_url = api_url  # Fallback

            # Extract directory path
            directory = "/".join(path.split("/")[:-1]) if "/" in path else ""
            
            file_info = {
                "path": path,
                "filename": path.split("/")[-1],
                "url": web_url,
                "directory": directory
            }
            results.append(file_info)

    logger.info(f"Found {len(results)} license files (detailed)")
    return results


def _scope_request(content, target):
    prompt = PROMPTS["copyright_scope"].format(
        target=target or "the described project", content=content,
    )
    return prompt, {"content": content}


def _scope_response(response, content):
    notices = copyright_scope.parse(response, content)
    if notices is None:
        logger.warning("Invalid copyright attribution, using existing fallback")
    return notices or copyright_scope.Notices()


def scoped_copyright(content: str, target: str) -> copyright_scope.Notices:
    if not USE_LLM or not content or not content.strip():
        return copyright_scope.Notices()
    try:
        prompt, context = _scope_request(content, target)
        response = complete_sync("copyright_scope", prompt, context=context)
        return _scope_response(response, content)
    except Exception as exc:
        logger.warning("Copyright attribution failed (%s)", type(exc).__name__)
        return copyright_scope.Notices()


async def scoped_copyright_async(content: str, target: str) -> copyright_scope.Notices:
    if not USE_LLM or not content or not content.strip():
        return copyright_scope.Notices()
    try:
        prompt, context = _scope_request(content, target)
        response = await complete_async("copyright_scope", prompt, context=context)
        return _scope_response(response, content)
    except Exception as exc:
        logger.warning("Copyright attribution failed (%s)", type(exc).__name__)
        return copyright_scope.Notices()


def extract_copyright_info(content: str) -> Optional[str]:
    """
    Extracts copyright information from text content.

    This function:
    - Uses LLM to analyze text
    - Identifies copyright notices
    - Handles different copyright formats
    - Extracts year and owner information

    Args:
        content (str): Text content to analyze
            Can be:
            - License file content
            - README content
            - Source file headers

    Returns:
        Optional[str]: Copyright notice if found, None otherwise
            Example: "Copyright (c) 2024 John Doe"
    """
    if not USE_LLM or not content or not content.strip():
        return None

    try:
        prompt = PROMPTS["copyright_extract"].format(content=content)
        llm_logger = logging.getLogger('llm_interaction')

        llm_logger.info("Copyright Extraction Request:")
        llm_logger.info(f"Prompt: {prompt}")

        response = complete_sync("copyright_extract", prompt, context={"content": content})

        llm_logger.info("Copyright Extraction Response:")
        llm_logger.info(f"Response: {response}")

        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                copyright_notice = result.get("copyright_notice")
                llm_logger.info(f"Extracted copyright notice: {copyright_notice}")
                return copyright_notice
            else:
                llm_logger.warning("No JSON found in copyright extraction response")
    except Exception as e:
        llm_logger.error(f"Failed to extract copyright info: {str(e)}", exc_info=True)
    return None


async def extract_copyright_info_async(
    content: str, *, target: str = "", fallback: Optional[str] = None,
) -> Optional[str]:
    """
    Async version of extract_copyright_info that uses the provider's async API.

    This should be used when called from within an already-running event loop.
    """
    if not USE_LLM or not content or not content.strip():
        return None

    if copyright_scope.enabled() and target:
        notices = await scoped_copyright_async(content, target)
        if not notices.project and not notices.additional:
            return None
        return notices.render(fallback or copyright_scope.default_notice(target))

    try:
        prompt = PROMPTS["copyright_extract"].format(content=content)
        llm_logger = logging.getLogger('llm_interaction')

        llm_logger.info("Copyright Extraction Request (async):")
        llm_logger.info(f"Prompt: {prompt}")

        response = await complete_async("copyright_extract", prompt, context={"content": content})

        llm_logger.info("Copyright Extraction Response (async):")
        llm_logger.info(f"Response: {response}")

        if response:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                copyright_notice = result.get("copyright_notice")
                llm_logger.info(f"Extracted copyright notice: {copyright_notice}")
                return copyright_notice
            else:
                llm_logger.warning("No JSON found in copyright extraction response (async)")
    except Exception as e:
        llm_logger.error(f"Failed to extract copyright info (async): {str(e)}", exc_info=True)
    return None


def construct_copyright_notice(year: str, owner: str, repo: str, ref: str, component_name: str, readme_content: Optional[str] = None, license_content: Optional[str] = None) -> str:
    """
    Constructs a copyright notice for a component.

    This function:
    - Extracts existing copyright notices
    - Falls back to repository metadata
    - Uses LLM for analysis if available
    - Constructs default notice if needed

    Args:
        api (GitHubAPI): GitHub API client
        owner (str): Repository owner
        repo (str): Repository name
        ref (str): Reference (branch/tag/commit)
        component_name (str): Name of the component
        readme_content (Optional[str]): README content
        license_content (Optional[str]): License content

    Returns:
        str: Constructed copyright notice
            Example: "Copyright (c) 2024 Component Name original author and authors"
    """
    # Try to extract copyright from content first
    copyright_notice = None

    # Combine README and license content for analysis
    combined_content = ""
    if readme_content:
        combined_content += readme_content + "\n\n"
    if license_content:
        combined_content += license_content

    if copyright_scope.enabled():
        notices = scoped_copyright(combined_content, component_name)
        return notices.render(f"Copyright (c) {year} {component_name} original author and authors")

    if combined_content:
        # Use LLM to analyze copyright information
        try:
            # prompt = f"""Analyze the following text and extract ONLY the copyright information. Return ONLY the copyright notice if found, or 'None' if no copyright notice is found. Do not include any other information or explanation.

            #             Text to analyze:
            #             {combined_content}
            #         """
            prompt = PROMPTS["copyright_analysis"].format(combined_content=combined_content)
            llm_logger = logging.getLogger('llm_interaction')

            llm_logger.info("Copyright Notice Construction Request:")
            llm_logger.info(f"Prompt: {prompt}")

            response = complete_sync("copyright_analysis", prompt, context={"content": combined_content})

            llm_logger.info("Copyright Notice Construction Response:")
            llm_logger.info(f"Response: {response}")

            if response:
                text = response.strip()
                if text and text.lower() != "none":
                    copyright_notice = text
                    llm_logger.info(f"Found copyright notice via LLM: {copyright_notice}")
                else:
                    llm_logger.info("No copyright notice found in LLM response")
        except Exception as e:
            llm_logger.error(f"Error using LLM for copyright analysis: {str(e)}", exc_info=True)

    # If no copyright found via LLM, construct one
    if not copyright_notice:
        copyright_notice = f"Copyright (c) {year} {component_name} original author and authors"
        llm_logger.info(f"Constructed default copyright notice: {copyright_notice}")

    return copyright_notice


async def construct_copyright_notice_async(
    year: str, owner: str, repo: str, ref: str, component_name: str,
    readme_content: Optional[str] = None, license_content: Optional[str] = None,
    *, defer_default: bool = False, font_mode: bool = False, target: Optional[str] = None,
    license_path: str = "",
) -> Optional[str]:
    """
    Constructs a copyright notice for a component asynchronously.

    This function:
    - Extracts existing copyright notices
    - Falls back to repository metadata
    - Uses LLM for analysis if available
    - Constructs default notice if needed

    Args:
        year (str): Year of copyright
        owner (str): Repository owner
        repo (str): Repository name
        ref (str): Reference (branch/tag/commit)
        component_name (str): Name of the component
        readme_content (Optional[str]): README content
        license_content (Optional[str]): License content
        defer_default: Leave missing notices blank until font fallbacks and final export.
        font_mode: Use the attribution instructions for font files and font pages.
        target: Software component under review, which may differ from the repository name.
        license_path: Selected license path relative to the component, if available.

    Returns:
        str: Constructed copyright notice
            Example: "Copyright (c) 2024 Component Name original author and authors"
    """
    copyright_notice = None
    combined_content = ""
    if readme_content:
        combined_content += readme_content + "\n\n"
    if license_content:
        combined_content += license_content
    llm_logger = logging.getLogger('llm_interaction')
    if not font_mode and copyright_scope.enabled():
        if readme_content and license_content:
            combined_content = f"README:\n{readme_content}\n\nLicense evidence:\n{license_content}"
        notices = await scoped_copyright_async(combined_content, target or component_name)
        if license_content and copyright_scope.bundled_path(license_path):
            notices = notices.restrict_bundled_file(license_content)
        if defer_default and not notices.project and not notices.additional:
            return None
        year_prefix = f"{year} " if year else ""
        return notices.render(f"Copyright (c) {year_prefix}{component_name} original author and authors")
    if combined_content:
        try:
            template = "font_copyright_analysis" if font_mode else "copyright_analysis"
            prompt = PROMPTS[template].format(combined_content=combined_content)
            llm_logger.info("Copyright Notice Construction Request:")
            llm_logger.info(f"Prompt: {prompt}")
            response = await complete_async("copyright_analysis", prompt, context={"content": combined_content})
            llm_logger.info("Copyright Notice Construction Response:")
            llm_logger.info(f"Response: {response}")
            if response:
                text = response.strip()
                if text and text.lower() != "none":
                    copyright_notice = text
                    llm_logger.info(f"Found copyright notice via LLM: {copyright_notice}")
                else:
                    llm_logger.info("No copyright notice found in LLM response")
        except Exception as e:
            llm_logger.error(f"Error using LLM for copyright analysis: {str(e)}", exc_info=True)
    if not copyright_notice and not defer_default:
        year_prefix = f"{year} " if year else ""
        copyright_notice = f"Copyright (c) {year_prefix}{component_name} original author and authors"
        llm_logger.info(f"Constructed default copyright notice: {copyright_notice}")
    return copyright_notice


def get_concluded_license(
    license_type: Optional[str], 
    readme_license: Optional[str] = None, 
    license_file_license: Optional[str] = None,
    status: Optional[str] = None,
) -> str:
    """
    确定最终的许可证类型。
    按优先级顺序选择：license_file_license > readme_license > license_type
    
    处理规则：
    1. 任何值为 None、NaN、"NOASSERTION" 的许可证视为无效
    2. 按优先级选择第一个有效的许可证
    3. 如果分析失败则返回 "Unreachable"，如果跳过/无法判断则返回 "Unknown"
    4. 只有分析正常完成但没有任何有效许可证证据时才返回 "Unlicensed"
    """
    def is_valid_license(lic: Any) -> bool:
        """判断许可证值是否有效"""
        if lic is None:
            return False
        # 处理 pandas 的 NaN
        if pd.isna(lic):
            return False
        # 确保是字符串类型
        try:
            lic_str = str(lic).strip().upper()
            return lic_str != "NOASSERTION" and lic_str != "NAN"
        except:
            return False
    
    # 按新的优先级顺序检查许可证
    if is_valid_license(license_file_license):
        return str(license_file_license).strip()
    
    if is_valid_license(readme_license):
        return str(readme_license).strip()
    
    if is_valid_license(license_type):
        return str(license_type).strip()

    normalized_status = str(status or "").strip().lower()
    if normalized_status == "error":
        return "Unreachable"
    if normalized_status == "skipped":
        return "Unknown"

    return "Unlicensed"


_RISK_CONFIG_CACHE: Optional[Dict[str, Any]] = None


def _load_risk_config() -> Dict[str, Any]:
    """Load license_risk.yaml on first use and cache it."""
    global _RISK_CONFIG_CACHE
    if _RISK_CONFIG_CACHE is not None:
        return _RISK_CONFIG_CACHE
    config_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "license_risk.yaml")
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except FileNotFoundError:
        logger.warning(f"license_risk.yaml not found at {config_path}; defaulting all risk_level to 'unknown'")
        raw = {}

    default = (raw.get("default") or "unknown").strip().lower()
    severity_order = [s.strip().lower() for s in (raw.get("severity_order") or ["high", "medium", "low", "unknown"])]
    license_to_risk: Dict[str, str] = {}
    for _, cat_def in (raw.get("categories") or {}).items():
        if not isinstance(cat_def, dict):
            continue
        risk = (cat_def.get("risk_level") or default).strip().lower()
        for lic in (cat_def.get("licenses") or []):
            if not isinstance(lic, str):
                continue
            license_to_risk[_normalize_license_id(lic)] = risk

    # Display labels are configurable via YAML; default to Chinese.
    default_labels = {"high": "高风险", "medium": "中风险", "low": "低风险", "unknown": "未知风险"}
    raw_labels = raw.get("labels") or {}
    labels = {**default_labels}
    if isinstance(raw_labels, dict):
        for k, v in raw_labels.items():
            if isinstance(k, str) and v is not None:
                labels[k.strip().lower()] = str(v)

    _RISK_CONFIG_CACHE = {
        "default": default,
        "severity_order": severity_order,
        "license_to_risk": license_to_risk,
        "labels": labels,
    }
    return _RISK_CONFIG_CACHE


def _normalize_license_id(lic: str) -> str:
    """Canonical key for matching SPDX identifiers in the risk table.

    Lower-cases, strips whitespace, drops the SPDX "+" suffix and any
    "-only" / "-or-later" qualifier so that GPL-3.0, GPL-3.0-only and
    GPL-3.0-or-later all map to the same risk entry.
    """
    s = lic.strip().lower().rstrip("+")
    for suffix in ("-or-later", "-only"):
        if s.endswith(suffix):
            s = s[: -len(suffix)]
            break
    return s


# 风险聚合中的结构性标记：不是真正的许可证，不参与风险计算。
# "Others" 由主流程在检测到第三方目录时追加（如 "MIT AND Others"），
# 含义是"另含成分未知的第三方代码"，整体风险应以其之前的表达式为准。
_NON_LICENSE_MARKERS = {"others"}

_SPDX_OPERATORS = {"AND", "OR", "WITH"}


class _SpdxSyntaxError(ValueError):
    """SPDX 表达式无法按语法解析。"""


def _severity_index(level: Optional[str], severity_order: List[str]) -> int:
    """severity_order 为「最严重在前」，因此索引越小风险越高。

    不在配置中的等级视为最轻，排在末尾。
    """
    try:
        return severity_order.index(level)
    except ValueError:
        return len(severity_order)


def _tokenize_spdx(expr: str) -> List[str]:
    """把 SPDX 表达式切成括号与标识符 token。"""
    return re.findall(r"\(|\)|[^\s()]+", expr)


def _risk_of_token(token: str, config: Dict[str, Any]) -> Optional[str]:
    """单个许可证标识符的风险等级；结构性标记返回 None（不参与聚合）。"""
    key = _normalize_license_id(token)
    if key in _NON_LICENSE_MARKERS:
        return None
    return config["license_to_risk"].get(key, config["default"])


def _combine_and(risks: List[Optional[str]], config: Dict[str, Any]) -> Optional[str]:
    """AND：需同时满足所有许可证，取其中风险最高的一个。"""
    present = [r for r in risks if r is not None]
    if not present:
        return None
    return min(present, key=lambda r: _severity_index(r, config["severity_order"]))


def _combine_or(risks: List[Optional[str]], config: Dict[str, Any]) -> Optional[str]:
    """OR：可任选其一，取其中风险最低的一个。

    风险未知的分支不能作为"最低风险"的依据——使用者无法依赖一个
    无法判定的许可证。因此只要存在可判定的分支，就在可判定的分支中取最低；
    全部无法判定时才返回未知。
    """
    present = [r for r in risks if r is not None]
    if not present:
        return None
    determinate = [r for r in present if r != config["default"]]
    candidates = determinate or present
    return max(candidates, key=lambda r: _severity_index(r, config["severity_order"]))


def _parse_spdx_term(tokens: List[str], pos: int, config: Dict[str, Any]):
    """term := '(' or_expr ')' | license [WITH exception]"""
    if pos >= len(tokens):
        raise _SpdxSyntaxError("表达式意外结束")

    token = tokens[pos]
    if token == "(":
        risk, pos = _parse_spdx_or(tokens, pos + 1, config)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise _SpdxSyntaxError("括号不匹配")
        return risk, pos + 1

    if token == ")" or token.upper() in _SPDX_OPERATORS:
        raise _SpdxSyntaxError(f"意外的 token: {token}")

    pos += 1
    # WITH 后跟的是例外条款，不改变许可证本身的风险等级
    if pos + 1 < len(tokens) and tokens[pos].upper() == "WITH":
        pos += 2
    return _risk_of_token(token, config), pos


def _parse_spdx_and(tokens: List[str], pos: int, config: Dict[str, Any]):
    """and_expr := term (AND term)*"""
    risks = []
    risk, pos = _parse_spdx_term(tokens, pos, config)
    risks.append(risk)
    while pos < len(tokens) and tokens[pos].upper() == "AND":
        risk, pos = _parse_spdx_term(tokens, pos + 1, config)
        risks.append(risk)
    return (risks[0] if len(risks) == 1 else _combine_and(risks, config)), pos


def _parse_spdx_or(tokens: List[str], pos: int, config: Dict[str, Any]):
    """or_expr := and_expr (OR and_expr)*  —— AND 的优先级高于 OR"""
    risks = []
    risk, pos = _parse_spdx_and(tokens, pos, config)
    risks.append(risk)
    while pos < len(tokens) and tokens[pos].upper() == "OR":
        risk, pos = _parse_spdx_and(tokens, pos + 1, config)
        risks.append(risk)
    return (risks[0] if len(risks) == 1 else _combine_or(risks, config)), pos


def _worst_risk_fallback(expr: str, config: Dict[str, Any]) -> Optional[str]:
    """解析失败时的降级策略：忽略运算符与括号，取所有许可证中的最高风险。

    表达式畸形时无法判断运算符语义，取最高风险是保守选择。
    """
    risks = []
    skip_next = False
    for token in _tokenize_spdx(expr or ""):
        if skip_next:  # WITH 后的例外条款
            skip_next = False
            continue
        if token in ("(", ")"):
            continue
        upper = token.upper()
        if upper == "WITH":
            skip_next = True
            continue
        if upper in _SPDX_OPERATORS:
            continue
        risks.append(_risk_of_token(token, config))
    return _combine_and(risks, config)


def evaluate_spdx_risk(expr: str, config: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """按 SPDX 运算符语义求表达式的整体风险等级。

    - ``AND``：必须同时遵守，取最高风险
    - ``OR``：可任选其一，取最低风险（AND 优先级高于 OR）
    - ``WITH``：例外条款不改变许可证本身的风险等级
    - ``Others``：结构性标记，不参与聚合（``"MIT AND Others"`` 的风险即 MIT 的风险）

    Returns:
        Optional[str]: 风险等级键；表达式为空或只含结构性标记时返回 ``None``。
    """
    config = config or _load_risk_config()
    tokens = _tokenize_spdx(expr or "")
    if not tokens:
        return None
    try:
        risk, pos = _parse_spdx_or(tokens, 0, config)
        if pos != len(tokens):
            raise _SpdxSyntaxError(f"存在无法解析的多余 token: {tokens[pos]}")
        return risk
    except _SpdxSyntaxError as e:
        logger.warning(f"SPDX 表达式解析失败，降级为取最高风险: {expr} ({e})")
        return _worst_risk_fallback(expr, config)


def extract_spdx_license_ids(expr: Optional[str]) -> Set[str]:
    """取出 SPDX 表达式中出现的全部许可证标识符（规范化后）。

    运算符、括号、``WITH`` 后的例外条款，以及 ``Others`` 之类的结构性标记
    都不是许可证，不计入结果。``NOASSERTION`` 表示"未判定"，同样不计入。
    """
    ids: Set[str] = set()
    skip_next = False
    for token in _tokenize_spdx(expr or ""):
        if skip_next:  # WITH 后的例外条款
            skip_next = False
            continue
        if token in ("(", ")"):
            continue
        upper = token.upper()
        if upper == "WITH":
            skip_next = True
            continue
        if upper in _SPDX_OPERATORS:
            continue
        key = _normalize_license_id(token)
        if key and key not in _NON_LICENSE_MARKERS and key != "noassertion":
            ids.add(key)
    return ids


def licenses_disagree(declared: Optional[str], observed: Optional[str]) -> bool:
    """判断两个许可证表达式是否互相矛盾（没有任何共同的许可证标识符）。

    只有在两边都能解析出标识符、且交集为空时才判为矛盾。``observed``
    仅仅比 ``declared`` 更细（例如额外列出了 bundled 许可证）不算矛盾，
    以免把"信息更完整"的结果误判成冲突。
    """
    declared_ids = extract_spdx_license_ids(declared)
    observed_ids = extract_spdx_license_ids(observed)
    if not declared_ids or not observed_ids:
        return False
    return declared_ids.isdisjoint(observed_ids)


def get_risk_level(concluded_license: Optional[str]) -> str:
    """Return the risk_level for a concluded license string.

    The input may be a single SPDX identifier ("BSD-3-Clause"), an SPDX
    expression ("Apache-2.0 AND MIT", "MIT OR GPL-3.0-only"), or the
    synthetic "Unlicensed" / empty value. Aggregation follows the SPDX
    operator semantics — see :func:`evaluate_spdx_risk`.
    """
    config = _load_risk_config()
    labels = config["labels"]

    def _label(level: str) -> str:
        return labels.get(level, level)

    if concluded_license is None or (isinstance(concluded_license, float) and pd.isna(concluded_license)):
        return _label(config["default"])

    expr = str(concluded_license).strip()
    if not expr:
        return _label(config["default"])

    risk = evaluate_spdx_risk(expr, config)
    return _label(risk or config["default"])


def _output_license_items(concluded_license: Optional[str]) -> tuple[List[str], str]:
    """生成展示列及风险列共用的去重项目，保留首次出现顺序。"""
    if concluded_license is None or (isinstance(concluded_license, float) and pd.isna(concluded_license)):
        return [], ""
    expr = str(concluded_license)
    # Others 是整行的第三方提示，选择和去重后再追加。
    marker_pattern = r"(?i)(?<![\w-])AND(?![\w-])(?:\s|\()+Others\b"
    markers = re.findall(marker_pattern, expr)
    marker = " ".join(re.sub(r"[()]", " ", markers[0]).split()) if markers else ""
    expr = " AND ".join(part.strip() for part in expr.split(";") if part.strip())
    if not expr.strip():
        return [], marker
    tokens = _tokenize_spdx(expr)
    try:
        selected, pos = _parse_output_license_and(tokens, 0, _load_risk_config())
        if pos != len(tokens):
            raise _SpdxSyntaxError(f"存在无法解析的多余 token: {tokens[pos]}")
        parts = [license_id for license_id, _ in selected if not marker or license_id.casefold() != "others"]
    except _SpdxSyntaxError as exc:
        # Preserve the existing text fallback for malformed input only.
        logger.warning("输出许可项目解析失败，保留原展示方式: %s (%s)", expr, exc)
        expr = re.sub(r"[()]", " ", expr)
        expr = re.sub(marker_pattern, " ", expr)
        parts = re.split(r"(?i)(?<![\w-])AND(?![\w-])", expr)
    items, seen = [], set()
    for part in parts:
        item = " ".join(part.split())
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            items.append(item)
    return items, marker


def append_others(expr: str, analysis) -> str:
    """Keep a verified project choice together when appending the third-party marker."""
    expr = (expr or "").strip()
    if not expr:
        return "Others"
    if expr.endswith(" AND Others"):
        return expr
    if (isinstance(analysis, dict) and analysis.get("license_file_evidence")
            and analysis.get("spdx_expression") == expr and " OR " in expr):
        expr = f"({expr})"
    return f"{expr} AND Others"


def format_concluded_license_semicolon(concluded_license: Optional[str]) -> Optional[str]:
    """展示无括号的去重分号项目，并保留 AND Others 提示。"""
    if concluded_license is None or (isinstance(concluded_license, float) and pd.isna(concluded_license)):
        return concluded_license
    items, marker = _output_license_items(concluded_license)
    return " ".join(part for part in ("; ".join(items), marker) if part)


def _parse_output_license_term(tokens: List[str], pos: int, config: Dict[str, Any]):
    if pos >= len(tokens):
        raise _SpdxSyntaxError("表达式意外结束")
    token = tokens[pos]
    if token == "(":
        items, pos = _parse_output_license_and(tokens, pos + 1, config)
        if pos >= len(tokens) or tokens[pos] != ")":
            raise _SpdxSyntaxError("括号不匹配")
        return items, pos + 1
    if token == ")" or token.upper() in _SPDX_OPERATORS:
        raise _SpdxSyntaxError(f"意外的 token: {token}")
    pos += 1
    license_id = token
    if pos < len(tokens) and tokens[pos].upper() == "WITH":
        if pos + 1 >= len(tokens) or tokens[pos + 1] in ("(", ")") or tokens[pos + 1].upper() in _SPDX_OPERATORS:
            raise _SpdxSyntaxError("WITH 缺少例外条款")
        license_id += " WITH " + tokens[pos + 1]
        pos += 2
    risk = _risk_of_token(token, config)
    return [(license_id, risk)], pos


def _parse_output_license_or(tokens: List[str], pos: int, config: Dict[str, Any]):
    """Resolve OR within one AND item by choosing its least risky branch."""
    branches = []
    items, pos = _parse_output_license_term(tokens, pos, config)
    branches.append(items)
    while pos < len(tokens) and tokens[pos].upper() == "OR":
        items, pos = _parse_output_license_term(tokens, pos + 1, config)
        branches.append(items)
    if len(branches) == 1:
        return branches[0], pos
    levels = [_combine_and([risk for _, risk in branch], config) for branch in branches]
    selected_level = _combine_or(levels, config)
    # Use the existing OR risk rule; ties retain the first branch.
    return branches[levels.index(selected_level)], pos


def _parse_output_license_and(tokens: List[str], pos: int, config: Dict[str, Any]):
    """Keep the risk of each AND item in source order; OR binds first."""
    items, pos = _parse_output_license_or(tokens, pos, config)
    all_items = list(items)
    while pos < len(tokens) and tokens[pos].upper() == "AND":
        items, pos = _parse_output_license_or(tokens, pos + 1, config)
        all_items.extend(items)
    return all_items, pos


def get_output_risk_levels(concluded_license: Optional[str]) -> str:
    """按展示列去重后的项目逐项计算风险，OR 取较低风险。"""
    config = _load_risk_config()
    labels = config["labels"]
    default_label = labels.get(config["default"], config["default"])
    items, _ = _output_license_items(concluded_license)
    output = [get_risk_level(item) for item in items]
    return ";".join(output) if output else default_label


def extract_thirdparty_dirs_column(df):
    """
    在DataFrame中增加一列thirdparty_dirs。
    如果license_analysis字段中的'thirdparty_dirs'非空，则提取出来，多个用逗号拼接，并加前缀提示。
    """
    def extract(row):
        analysis = row.get("license_analysis")
        dirs = None
        if isinstance(analysis, dict):
            dirs = analysis.get("thirdparty_dirs")
        if dirs and isinstance(dirs, list) and len(dirs) > 0:
            joined = ",".join(dirs)
            return f"本项目包含第三方组件，请关注：{joined} 目录"
        return ""
    df = df.copy()
    df["thirdparty_dirs"] = df.apply(extract, axis=1)
    return df


def find_top_level_thirdparty_dirs(tree: List[Dict]) -> List[str]:
    """
    查找仓库tree中所有顶层第三方目录（不递归子目录）。
    只返回最后一级为配置关键词的目录路径。
    """
    thirdparty_dirs = []
    for item in tree:
        if item.get("type") == "tree":
            path = item.get("path", "")
            last_part = path.lower().split("/")[-1]
            if last_part in THIRD_PARTY_KEYWORDS:
                thirdparty_dirs.append(path)
    return thirdparty_dirs

async def is_url_reachable(url: str, timeout: float = 8.0) -> bool:
    """检查 URL 是否可访问（2xx/3xx 视为有效）。

    先发 HEAD 请求；部分站点对 HEAD 返回 403/405，此时降级为 GET 再判断。
    任何网络异常 / 超时均视为不可访问，由调用方决定回退行为。
    """
    import aiohttp

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) LicenseDetector/1.0",
    }
    try:
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        async with aiohttp.ClientSession(timeout=client_timeout, headers=headers) as session:
            try:
                async with session.head(url, allow_redirects=True) as resp:
                    if resp.status < 400:
                        return True
                    if resp.status not in (403, 405):
                        return False
            except aiohttp.ClientError:
                pass  # HEAD 不被支持或连接异常，降级为 GET 再试一次
            async with session.get(url, allow_redirects=True) as resp:
                return resp.status < 400
    except Exception:
        return False


def find_top_level_thirdparty_dirs_local(root_dir: str) -> List[str]:
    """
    在本地目录下查找所有顶层第三方目录（不递归子目录）。
    只返回最后一级为配置关键词的目录路径（相对root_dir）。
    """
    thirdparty_dirs = []
    for dirpath, dirnames, _ in os.walk(root_dir):
        for d in dirnames:
            last_part = d.lower()
            if last_part in THIRD_PARTY_KEYWORDS:
                rel_path = os.path.relpath(os.path.join(dirpath, d), root_dir)
                thirdparty_dirs.append(rel_path)
        # 只查root_dir下的所有子目录（不递归更深层）
        break
    return thirdparty_dirs


# ============================================================================
# Package URL (purl) 解析
# ============================================================================
# 纯字符串处理，无外部依赖，供入口层把 purl 翻译成各生态既有的注册表 URL。
# 规范：https://github.com/package-url/purl-spec
#   pkg:type/namespace/name@version?qualifiers#subpath

class ParsedPurl(NamedTuple):
    """解析后的 purl 各组成部分（均已 percent-decode）。"""
    type: str
    namespace: Optional[str]
    name: str
    version: Optional[str]
    qualifiers: Dict[str, str]
    subpath: Optional[str]

    @property
    def full_name(self) -> str:
        """带 namespace 的完整包名，npm scope 场景下即 ``@scope/name``。"""
        return f"{self.namespace}/{self.name}" if self.namespace else self.name

    @property
    def component_name(self) -> str:
        """回填 name 列用的组件名。

        npm 的 scope 是包名的一部分（``@scope/name``），必须整体带上；
        其余生态的 namespace 是 groupId / 模块路径等定位信息，不属于组件名，
        沿用各自 handler 期望的短名（如 maven 的 artifactId）。
        Go 模块主版本 >=2 时 purl 的 name 段会是版本后缀（如 ``v2``，
        见 ``pkg:golang/github.com/alicebob/miniredis/v2``），并非组件名，
        此时回退到 namespace 末段（``miniredis``）。
        """
        if self.type == "npm":
            return self.full_name
        if self.type == "golang" and re.fullmatch(r"v\d+", self.name) and self.namespace:
            tail = self.namespace.rstrip("/").split("/")[-1]
            if tail:
                return tail
        return self.name


def is_purl(value: Any) -> bool:
    """判断输入是否为 purl（以 ``pkg:`` 开头，大小写不敏感）。"""
    if not isinstance(value, str):
        return False
    return value.strip().lower().startswith("pkg:")


def _decode_purl_component(value: str) -> str:
    """purl 各段均为 percent-encoded，解码后再使用。"""
    from urllib.parse import unquote
    return unquote(value)


def parse_purl(value: Any) -> Optional[ParsedPurl]:
    """把 purl 字符串解析为 :class:`ParsedPurl`，无法解析时返回 ``None``。

    解析顺序遵循规范：先切 ``#subpath``，再切 ``?qualifiers``，
    再从右侧切 ``@version``，剩余部分按 ``/`` 拆成 type / namespace / name。
    """
    if not is_purl(value):
        return None

    try:
        remainder = value.strip()
        # scheme：pkg: 之后允许出现历史遗留的 //
        remainder = remainder[len("pkg:"):].lstrip("/")

        subpath = None
        if "#" in remainder:
            remainder, raw_subpath = remainder.split("#", 1)
            subpath = _decode_purl_component(raw_subpath).strip("/") or None

        qualifiers: Dict[str, str] = {}
        if "?" in remainder:
            remainder, raw_qualifiers = remainder.split("?", 1)
            for pair in raw_qualifiers.split("&"):
                if not pair or "=" not in pair:
                    continue
                key, raw_val = pair.split("=", 1)
                decoded = _decode_purl_component(raw_val)
                if key.strip() and decoded:
                    qualifiers[key.strip().lower()] = decoded

        version = None
        if "@" in remainder:
            # name 中的 @ 必须编码，因此最后一个 @ 之后即为 version
            remainder, raw_version = remainder.rsplit("@", 1)
            version = _decode_purl_component(raw_version).strip() or None

        parts = [p for p in remainder.split("/") if p]
        if len(parts) < 2:
            logger.warning(f"purl 缺少 type 或 name，无法解析: {value}")
            return None

        purl_type = _decode_purl_component(parts[0]).lower()
        name = _decode_purl_component(parts[-1])
        namespace = "/".join(_decode_purl_component(p) for p in parts[1:-1]) or None

        # 类型相关的大小写 / 分隔符归一（规范要求）
        if purl_type == "pypi":
            name = name.lower().replace("_", "-")
        elif purl_type in {"npm", "golang"}:
            name = name.lower()
            if namespace:
                namespace = namespace.lower()

        if not name:
            logger.warning(f"purl 解析出空 name: {value}")
            return None

        return ParsedPurl(
            type=purl_type,
            namespace=namespace,
            name=name,
            version=version,
            qualifiers=qualifiers,
            subpath=subpath,
        )
    except Exception as e:
        logger.warning(f"解析 purl 失败 {value}: {e}")
        return None


# Debian / Ubuntu 常见发行代号，用于在 purl 未给出 namespace 时判定发行版。
# 只需覆盖仍在用的版本；判定不出来时调用方会两个发行版都试一次。
_UBUNTU_SERIES = {
    "trusty", "xenial", "bionic", "focal", "impish", "jammy", "kinetic",
    "lunar", "mantic", "noble", "oracular", "plucky", "questing",
}
_DEBIAN_SERIES = {
    "wheezy", "jessie", "stretch", "buster", "bullseye", "bookworm",
    "trixie", "forky", "sid", "unstable", "stable", "testing", "experimental",
}


def infer_deb_vendor(
    namespace: Optional[str] = None,
    version: Optional[str] = None,
    qualifiers: Optional[Dict[str, str]] = None,
) -> str:
    """推断 deb 包属于 Debian 还是 Ubuntu，返回 ``"debian"`` / ``"ubuntu"``。

    判定顺序：purl 的 namespace > distro qualifier > 版本号特征。
    这只是一个起点——调用方在此发行版查不到时会自动尝试另一个，
    因此判错不会导致失败，只是多一次请求。
    """
    if namespace:
        ns = namespace.strip().lower()
        if "ubuntu" in ns:
            return "ubuntu"
        if "debian" in ns:
            return "debian"

    distro = ((qualifiers or {}).get("distro") or "").strip().lower()
    if distro:
        if "ubuntu" in distro:
            return "ubuntu"
        if "debian" in distro:
            return "debian"
        # distro 常写成发行代号，如 distro=jammy / distro=bookworm
        series = distro.split("-")[0]
        if series in _UBUNTU_SERIES:
            return "ubuntu"
        if series in _DEBIAN_SERIES:
            return "debian"

    # Ubuntu 的 revision 里一定带 "ubuntu"（如 3.137ubuntu1）；
    # Debian 的安全更新则形如 1.2.3-4+deb12u1
    ver = (version or "").strip().lower()
    if "ubuntu" in ver:
        return "ubuntu"
    return "debian"


def _normalize_vcs_url(vcs_url: str) -> Optional[str]:
    """把 SBOM 常见的 vcs_url 归一为可直接访问的仓库地址。

    形如 ``git+https://github.com/o/r.git@abc123`` -> ``https://github.com/o/r``。
    """
    url = vcs_url.strip()
    if not url:
        return None
    if "+" in url.split("://", 1)[0]:
        url = url.split("+", 1)[1]
    if url.startswith("git@github.com:"):
        url = "https://github.com/" + url[len("git@github.com:"):]
    # 去掉 vcs_url 尾部的 @revision（协议里的 :// 不受影响）
    scheme, sep, rest = url.partition("://")
    if sep and "@" in rest:
        rest = rest.rsplit("@", 1)[0]
        url = f"{scheme}://{rest}"
    if url.endswith(".git"):
        url = url[: -len(".git")]
    return url or None


def purl_to_url(purl: ParsedPurl) -> Optional[str]:
    """把解析后的 purl 映射为现有流程已经支持的注册表 URL。

    只产出各生态 handler 今天已经能识别的 URL 形状（不带版本），
    版本信息由调用方通过 ``version`` 参数单独传递，保持原有处理逻辑不变。
    未覆盖的 type 返回 ``None``，由调用方决定回退策略。
    """
    if purl is None:
        return None

    t = purl.type
    ns = purl.namespace
    name = purl.name

    if t == "npm":
        return f"https://www.npmjs.com/package/{purl.full_name}"
    if t == "pypi":
        return f"https://pypi.org/project/{name}"
    if t == "maven":
        # groupId 必需，缺失时无法定位构件
        return f"https://mvnrepository.com/artifact/{ns}/{name}" if ns else None
    if t == "golang":
        return f"https://pkg.go.dev/{purl.full_name}"
    if t == "cargo":
        return f"https://crates.io/crates/{name}"
    if t == "pub":
        return f"https://pub.dev/packages/{name}"
    if t == "nuget":
        return f"https://www.nuget.org/packages/{name}"
    if t == "github":
        return f"https://github.com/{ns}/{name}" if ns else None
    if t == "deb":
        # 发行版判定只是起点，deb_utils 在此发行版查不到时会自动换另一个
        vendor = infer_deb_vendor(ns, purl.version, purl.qualifiers)
        version_segment = f"/{purl.version}" if purl.version else ""
        if vendor == "ubuntu":
            return f"https://launchpad.net/ubuntu/+source/{name}{version_segment}"
        return f"https://sources.debian.org/src/{name}{version_segment}/"

    # generic 及未覆盖的 type：优先用 qualifier 里显式给出的下载 / 仓库地址，
    # 命中后可复用归档兜底或 GitHub 主流程，避免无谓的 LLM 查找。
    download_url = purl.qualifiers.get("download_url")
    if download_url:
        return download_url
    vcs_url = purl.qualifiers.get("vcs_url")
    if vcs_url:
        normalized = _normalize_vcs_url(vcs_url)
        if normalized:
            return normalized
    return None


def is_blank_value(value: Any) -> bool:
    """判断输入是否为空值（None / NaN / 空白字符串）。"""
    if value is None:
        return True
    if isinstance(value, float) and value != value:  # NaN
        return True
    if isinstance(value, str) and not value.strip():
        return True
    return False


def fill_blank_copyright_notices(output_df: pd.DataFrame) -> pd.DataFrame:
    """Fill empty notices only after the output table has been assembled."""
    if "copyright_notice" not in output_df.columns:
        output_df["copyright_notice"] = None
    blank = output_df["copyright_notice"].isna() | output_df["copyright_notice"].map(
        lambda value: isinstance(value, str) and not value.strip()
    )
    if blank.any():
        names = output_df["input_name"] if "input_name" in output_df.columns else pd.Series("", index=output_df.index)
        output_df.loc[blank, "copyright_notice"] = names.loc[blank].map(
            lambda name: copyright_scope.default_notice('' if pd.isna(name) else name)
        )
    return output_df
