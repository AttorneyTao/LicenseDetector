"""
FastAPI application for exposing license analysis as a service
"""

import os
from contextlib import nullcontext
import sys
import logging
import asyncio
import tempfile
import io
import uuid
import json
from pathlib import Path
from datetime import datetime
from typing import Annotated, Optional, AsyncGenerator

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse, RedirectResponse
from starlette.background import BackgroundTask
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

# Import existing modules
from core.github_utils import GitHubAPI, process_github_repository
from core.font_utils import process_font_entry
from core.config import MAX_CONCURRENCY, RESULT_COLUMNS_ORDER
from core.utils import get_concluded_license, extract_thirdparty_dirs_column, analyze_license_content_async, get_output_risk_levels, format_concluded_license_semicolon, fill_blank_copyright_notices, read_input_excel, get_input_metadata, INPUT_METADATA_FIELDS
from core.logging_utils import setup_logging
from core.purl_fallback import retry_with_purl
from core.license_links import prefer_license_webpage
from core.email_utils import send_analysis_result, EmailConfig
from core.go_utils import get_github_url_from_pkggo, build_versioned_pkggo_license_url
from core.npm_utils import is_npm_package_url, process_npm_repository
from core.pubdev_utils import get_github_url_from_pubdev, process_pubdev_package
from core.crate_utils import parse_crates_io_reference, process_crate_repository
from core.maven_utils import (
    analyze_maven_repository_url,
    build_maven_repository_result,
    build_versioned_maven_license_url,
    is_maven_repository_url,
)
from core.archive_utils import is_direct_archive_url, process_direct_archive_url
from core.r_utils import parse_r_reference, process_r_package
from core.conda_utils import is_conda_package_url, process_conda_package
from core.huggingface_utils import is_huggingface_url, process_huggingface_repository
from core.deb_utils import is_deb_package_url, process_deb_package

import pandas as pd
from tqdm import tqdm
from pydantic import BaseModel

# Setup logging
loggers = setup_logging()
logger = loggers.get("main", logging.getLogger(__name__))


# ============================================================================
# Streaming Log Handler for API Responses
# ============================================================================
class AsyncStreamingLogHandler(logging.Handler):
    """自定义处理器，用于捕获特定级别的日志"""
    def __init__(self, log_queue: asyncio.Queue, min_level: int = logging.INFO):
        super().__init__()
        self.log_queue = log_queue
        self.min_level = min_level
    
    def emit(self, record: logging.LogRecord):
        """将日志消息发送到队列"""
        if record.levelno >= self.min_level:
            try:
                message = self.format(record)
                # 不阻塞，直接放入队列
                if not self.log_queue.full():
                    self.log_queue.put_nowait(message)
            except Exception:
                self.handleError(record)


class TqdmStreamingIO(io.StringIO):
    """用于捕获tqdm输出的自定义IO类"""
    def __init__(self, log_queue: asyncio.Queue):
        super().__init__()
        self.log_queue = log_queue

    def write(self, s):
        if s.strip():  # 只记录非空行
            try:
                if not self.log_queue.full():
                    self.log_queue.put_nowait(s.rstrip())
            except Exception:
                pass
        return super().write(s)


# ============================================================================
# Global SSE Broadcaster
# ============================================================================
MAX_SSE_SUBSCRIBERS = 10


class _Broadcaster:
    """Registry of per-client asyncio.Queues for SSE delivery."""

    def __init__(self):
        self._subscribers: list = []
        self._lock = asyncio.Lock()

    async def subscribe(self):
        async with self._lock:
            if len(self._subscribers) >= MAX_SSE_SUBSCRIBERS:
                return None
            q: asyncio.Queue = asyncio.Queue(maxsize=200)
            self._subscribers.append(q)
            return q

    async def unsubscribe(self, q: asyncio.Queue) -> None:
        async with self._lock:
            try:
                self._subscribers.remove(q)
            except ValueError:
                pass

    def broadcast(self, message: str) -> None:
        """Non-blocking broadcast to all subscriber queues (drops if full)."""
        for q in self._subscribers:
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                pass


broadcaster = _Broadcaster()


def _classify_log_type(msg: str) -> str:
    """Mirror the classification logic in stream-parser.js."""
    if "[PROGRESS]" in msg or "[DOWNLOAD_PROGRESS]" in msg or "已完成" in msg:
        return "progress"
    if "[SUCCESS]" in msg or "成功" in msg or "完成" in msg:
        return "success"
    if "[ERROR]" in msg or "ERROR" in msg or "失败" in msg or "错误" in msg:
        return "error"
    if "[WARNING]" in msg or "WARNING" in msg or "警告" in msg:
        return "warning"
    if "[START]" in msg or "开始处理" in msg or "开始分析" in msg:
        return "start"
    return "info"


class GlobalBroadcastLogHandler(logging.Handler):
    """Pushes every INFO+ log record to the global SSE broadcaster as JSON."""

    def __init__(self, job_id: str, min_level: int = logging.INFO):
        super().__init__()
        self.job_id = job_id
        self.min_level = min_level

    def emit(self, record: logging.LogRecord) -> None:
        if record.levelno < self.min_level:
            return
        try:
            raw = self.format(record)
            msg_type = _classify_log_type(raw)
            payload = json.dumps({
                "job_id": self.job_id,
                "type": msg_type,
                "message": raw,
                "timestamp": datetime.utcnow().isoformat() + "Z"
            }, ensure_ascii=False)
            broadcaster.broadcast(payload)
        except Exception:
            self.handleError(record)


# Create FastAPI app
app = FastAPI(
    title="GitHub License Analyzer API",
    description="API for analyzing GitHub repository licenses",
    version="0.1.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global API instance
_api_instance = None


async def get_github_api():
    """Get or create GitHub API instance"""
    global _api_instance
    if _api_instance is None:
        _api_instance = GitHubAPI()
        await _api_instance.initialize()
    return _api_instance


@app.on_event("startup")
async def startup_event():
    """Initialize API on startup"""
    logger.info("API启动中...")
    try:
        api = await get_github_api()
        logger.info("GitHub API客户端初始化成功")
    except Exception as e:
        logger.error(f"API初始化失败: {e}", exc_info=True)


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("API关闭中...")
    global _api_instance
    if _api_instance:
        try:
            close = getattr(_api_instance, "close", None)
            if callable(close):
                await close()
        except Exception as e:
            logger.warning(f"关闭 API 实例时出错（忽略，继续关闭）: {e}")


@app.get("/")
async def root():
    """Redirect to frontend"""
    return RedirectResponse(url="/static/index.html")


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "service": "GitHub License Analyzer API"
    }


class DetectLicenseRequest(BaseModel):
    text: str
    source_url: Optional[str] = None


@app.post("/api/v1/detect-license")
async def detect_license(request: DetectLicenseRequest):
    """
    根据文本识别 SPDX license expression。

    请求体（JSON）：
    - **text**: 许可证文本内容（必填）
    - **source_url**: 文本来源 URL（可选，仅用于结果追溯）

    返回 LLM 分析结果，包含：
    - **spdx_expression**: SPDX 表达式，如 `Apache-2.0 AND (MIT AND BSD-3-Clause)`
    - **licenses**: 识别出的主许可证列表
    - **bundled_licenses**: 嵌入的第三方许可证列表
    - **is_dual_licensed**: 是否双重许可
    - **license_relationship**: 许可证关系（AND / OR）
    - **confidence**: 置信度（0.0–1.0）
    - **source_url**: 原始来源 URL
    """
    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="text 字段不能为空")

    result = await analyze_license_content_async(
        content=request.text.strip(),
        source_url=request.source_url
    )
    return JSONResponse(content=result)


@app.get("/api/v1/logs/live")
async def live_logs():
    """SSE stream of all API activity for the frontend monitor panel."""
    q = await broadcaster.subscribe()
    if q is None:
        raise HTTPException(status_code=503, detail="Too many monitor connections (max 10)")

    async def event_stream() -> AsyncGenerator[str, None]:
        yield "data: " + json.dumps({
            "job_id": "system",
            "type": "info",
            "message": "已连接到服务器日志流",
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }, ensure_ascii=False) + "\n\n"

        try:
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield f"data: {msg}\n\n"
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            await broadcaster.unsubscribe(q)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive"
        }
    )


FontMode = Annotated[bool, Form(description="设为 true 时整张表按字体审核，默认按软件包审核。")]


@app.post("/api/v1/analyze")
async def analyze_licenses(
    file: UploadFile = File(...),
    email: str = Form(...),
    smtp_server: Optional[str] = Form(None),
    smtp_port: Optional[int] = Form(None),
    email_subject: Optional[str] = Form(None),
    font: FontMode = False,
):
    """
    分析许可证信息并发送结果到邮箱

    Args:
        file: 上传的Excel文件 (input.xlsx)
        font: 整张表按字体审核（默认 false，按软件包审核）
        email: 接收结果的邮箱地址
        smtp_server: SMTP服务器地址（可选，使用环境变量）
        smtp_port: SMTP端口（可选，使用环境变量）
        email_subject: 邮件主题（可选，未指定时使用默认主题）

    Returns:
        分析结果和邮件发送状态
    """
    temp_input = None
    temp_output = None
    job_id = str(uuid.uuid4())[:8]
    global_handler = GlobalBroadcastLogHandler(job_id=job_id)
    global_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    _main_logger = logging.getLogger('__main__')
    _core_logger = logging.getLogger('main')
    _main_logger.addHandler(global_handler)
    _core_logger.addHandler(global_handler)

    try:
        broadcaster.broadcast(json.dumps({
            "job_id": job_id, "type": "start",
            "message": f"[START] 作业 {job_id}: 开始处理文件 {file.filename}",
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }, ensure_ascii=False))

        # 验证邮箱格式
        if not email or "@" not in email:
            raise HTTPException(status_code=400, detail="无效的邮箱地址")

        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_input:
            temp_input = tmp_input.name
            content = await file.read()
            tmp_input.write(content)
            tmp_input.flush()

        logger.info(f"接收到文件: {file.filename}, 保存至: {temp_input}")

        # 读取Excel文件
        try:
            df = read_input_excel(temp_input)
            logger.info(f"读取了 {len(df)} 行数据")
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"无法读取Excel文件: {str(e)}"
            )

        # 初始化API
        api = await get_github_api()

        # 处理仓库
        logger.info("开始处理字体..." if font else "开始处理仓库...")
        results = await _process_repositories(api, df, font=font)

        # 生成输出
        logger.info("生成输出文件...")
        output_df = _generate_output(results)

        # 保存输出文件
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_output:
            temp_output = tmp_output.name

        with pd.ExcelWriter(temp_output, engine='openpyxl') as writer:
            output_df.to_excel(writer, sheet_name='分析结果', index=False)

        logger.info(f"输出文件已保存: {temp_output}")

        # 发送邮件
        logger.info(f"发送结果到邮箱: {email}")
        email_config = None
        if smtp_server or smtp_port:
            email_config = EmailConfig(
                smtp_server=smtp_server,
                smtp_port=smtp_port
            )

        email_sent = send_analysis_result(
            recipient_email=email,
            output_file_path=temp_output,
            smtp_config=email_config,
            subject=email_subject
        )

        # 返回结果
        return {
            "status": "success",
            "message": "分析完成" + ("，结果已发送至邮箱" if email_sent else "，但邮件发送失败"),
            "processed_rows": len(results),
            "email_sent": email_sent,
            "email": email,
            "timestamp": datetime.now().isoformat()
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理请求时出错: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"处理失败: {str(e)}"
        )
    finally:
        _main_logger.removeHandler(global_handler)
        _core_logger.removeHandler(global_handler)
        broadcaster.broadcast(json.dumps({
            "job_id": job_id, "type": "success",
            "message": f"[SUCCESS] 作业 {job_id}: 处理完成",
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }, ensure_ascii=False))
        # 清理临时文件
        if temp_input and os.path.exists(temp_input):
            try:
                os.unlink(temp_input)
                logger.debug(f"已删除临时输入文件: {temp_input}")
            except Exception as e:
                logger.warning(f"删除临时输入文件失败: {e}")

        if temp_output and os.path.exists(temp_output):
            try:
                os.unlink(temp_output)
                logger.debug(f"已删除临时输出文件: {temp_output}")
            except Exception as e:
                logger.warning(f"删除临时输出文件失败: {e}")


@app.post("/api/v1/analyze-and-download")
async def analyze_and_download(
    file: UploadFile = File(...),
    font: FontMode = False,
):
    """
    分析许可证信息并返回Excel文件（不发送邮件）
    
    Args:
        file: 上传的Excel文件 (input.xlsx)
        font: 整张表按字体审核（默认 false，按软件包审核）
        
    Returns:
        输出Excel文件
    """
    temp_input = None
    temp_output = None
    job_id = str(uuid.uuid4())[:8]
    global_handler = GlobalBroadcastLogHandler(job_id=job_id)
    global_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    _main_logger = logging.getLogger('__main__')
    _core_logger = logging.getLogger('main')
    _main_logger.addHandler(global_handler)
    _core_logger.addHandler(global_handler)

    try:
        broadcaster.broadcast(json.dumps({
            "job_id": job_id, "type": "start",
            "message": f"[START] 作业 {job_id}: 开始处理文件 {file.filename}",
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }, ensure_ascii=False))

        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_input:
            temp_input = tmp_input.name
            content = await file.read()
            tmp_input.write(content)
            tmp_input.flush()

        logger.info(f"接收到文件: {file.filename}, 保存至: {temp_input}")

        # 读取Excel文件
        try:
            df = read_input_excel(temp_input)
            logger.info(f"读取了 {len(df)} 行数据")
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"无法读取Excel文件: {str(e)}"
            )

        # 初始化API
        api = await get_github_api()

        # 处理仓库
        logger.info("开始处理字体..." if font else "开始处理仓库...")
        results = await _process_repositories(api, df, font=font)

        # 生成输出
        logger.info("生成输出文件...")
        output_df = _generate_output(results)

        # 保存输出文件
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_output:
            temp_output = tmp_output.name

        with pd.ExcelWriter(temp_output, engine='openpyxl') as writer:
            output_df.to_excel(writer, sheet_name='分析结果', index=False)

        logger.info(f"输出文件已保存: {temp_output}")

        # 返回文件，文件发送完成后由 BackgroundTask 删除
        def _cleanup_output(path: str):
            if path and os.path.exists(path):
                try:
                    os.unlink(path)
                    logger.debug(f"已删除临时输出文件: {path}")
                except Exception as ex:
                    logger.warning(f"删除临时输出文件失败: {ex}")

        return FileResponse(
            path=temp_output,
            filename=f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
            media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
            background=BackgroundTask(_cleanup_output, temp_output)
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理请求时出错: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"处理失败: {str(e)}"
        )
    finally:
        _main_logger.removeHandler(global_handler)
        _core_logger.removeHandler(global_handler)
        broadcaster.broadcast(json.dumps({
            "job_id": job_id, "type": "success",
            "message": f"[SUCCESS] 作业 {job_id}: 处理完成",
            "timestamp": datetime.utcnow().isoformat() + "Z"
        }, ensure_ascii=False))
        if temp_input and os.path.exists(temp_input):
            try:
                os.unlink(temp_input)
                logger.debug(f"已删除临时输入文件: {temp_input}")
            except Exception as e:
                logger.warning(f"删除临时输入文件失败: {e}")


@app.post("/api/v1/analyze-stream")
async def analyze_with_stream(
    file: UploadFile = File(...),
    font: FontMode = False,
):
    """
    分析许可证信息并流式返回日志（错误、警告和进度条）
    
    Args:
        file: 上传的Excel文件 (input.xlsx)
        font: 整张表按字体审核（默认 false，按软件包审核）
        
    Returns:
        流式日志响应
    """
    async def log_generator() -> AsyncGenerator[str, None]:
        temp_input = None
        job_id = str(uuid.uuid4())[:8]

        try:
            # 创建日志队列（容纳更多日志消息）
            log_queue: asyncio.Queue = asyncio.Queue(maxsize=500)

            # 创建临时文件
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_input:
                temp_input = tmp_input.name
                content = await file.read()
                tmp_input.write(content)
                tmp_input.flush()

            # 添加流式日志处理器
            stream_handler = AsyncStreamingLogHandler(
                log_queue=log_queue,
                min_level=logging.INFO
            )
            stream_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            )
            global_handler = GlobalBroadcastLogHandler(job_id=job_id)
            global_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            )

            # 为所有相关日志记录器添加处理器
            main_logger = logging.getLogger('__main__')
            main_logger.addHandler(stream_handler)
            main_logger.addHandler(global_handler)

            # 也添加到实际使用的日志记录器
            core_logger = logging.getLogger('main')
            core_logger.addHandler(stream_handler)
            core_logger.addHandler(global_handler)

            try:
                broadcaster.broadcast(json.dumps({
                    "job_id": job_id, "type": "start",
                    "message": f"[START] 作业 {job_id}: 开始处理文件 {file.filename}",
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }, ensure_ascii=False))
                yield f"[START] 开始处理文件: {file.filename}\n"

                # 读取Excel文件
                try:
                    df = read_input_excel(temp_input)
                    yield f"[INFO] 读取了 {len(df)} 行数据\n"
                except Exception as e:
                    yield f"[ERROR] 无法读取Excel文件: {str(e)}\n"
                    return

                # 初始化API
                api = await get_github_api()
                yield "[INFO] GitHub API 客户端已初始化\n"

                # 处理仓库（带流式日志）
                yield "[INFO] 开始处理字体...\n" if font else "[INFO] 开始处理仓库...\n"

                # 创建一个任务来处理仓库
                process_task = asyncio.create_task(
                    _process_repositories(api, df, log_queue, font=font)
                )

                # 实时读取日志队列
                while not process_task.done():
                    try:
                        # 尝试从队列中获取日志（非阻塞）
                        try:
                            log_msg = log_queue.get_nowait()
                            yield f"{log_msg}\n"
                        except asyncio.QueueEmpty:
                            # 队列为空，等待一下再继续
                            await asyncio.sleep(0.05)
                    except Exception as e:
                        yield f"[ERROR] 日志处理错误: {str(e)}\n"
                        break

                # 等待任务完成
                results = await process_task

                # 输出所有剩余的队列消息
                while True:
                    try:
                        log_msg = log_queue.get_nowait()
                        yield f"{log_msg}\n"
                    except asyncio.QueueEmpty:
                        break

                broadcaster.broadcast(json.dumps({
                    "job_id": job_id, "type": "success",
                    "message": f"[SUCCESS] 作业 {job_id}: 处理完成，共处理 {len(results)} 行数据",
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }, ensure_ascii=False))
                yield f"[SUCCESS] 处理完成，共处理 {len(results)} 行数据\n"

            finally:
                # 移除处理器
                main_logger.removeHandler(stream_handler)
                main_logger.removeHandler(global_handler)
                core_logger.removeHandler(global_handler)

        except Exception as e:
            yield f"[ERROR] 处理请求时出错: {str(e)}\n"
        finally:
            # 清理临时文件
            if temp_input and os.path.exists(temp_input):
                try:
                    os.unlink(temp_input)
                except Exception:
                    pass

    return StreamingResponse(
        log_generator(),
        media_type="text/plain; charset=utf-8"
    )


@app.post("/api/v1/analyze-stream-email")
async def analyze_with_stream_and_email(
    file: UploadFile = File(...),
    email: str = Form(...),
    smtp_server: Optional[str] = Form(None),
    smtp_port: Optional[int] = Form(None),
    email_subject: Optional[str] = Form(None),
    font: FontMode = False,
):
    """
    分析许可证信息，流式返回日志，完成后发送邮件

    Args:
        file: 上传的Excel文件 (input.xlsx)
        font: 整张表按字体审核（默认 false，按软件包审核）
        email: 接收结果的邮箱地址
        smtp_server: SMTP服务器地址（可选）
        smtp_port: SMTP端口（可选）
        email_subject: 邮件主题（可选，未指定时使用默认主题）

    Returns:
        流式日志响应，最后输出邮件发送状态
    """
    async def log_generator() -> AsyncGenerator[str, None]:
        temp_input = None
        temp_output = None
        job_id = str(uuid.uuid4())[:8]

        try:
            # 验证邮箱格式
            if not email or "@" not in email:
                yield "[ERROR] 无效的邮箱地址\n"
                return

            # 创建日志队列（容纳更多日志消息）
            log_queue: asyncio.Queue = asyncio.Queue(maxsize=500)

            # 创建临时文件
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_input:
                temp_input = tmp_input.name
                content = await file.read()
                tmp_input.write(content)
                tmp_input.flush()

            # 添加流式日志处理器
            stream_handler = AsyncStreamingLogHandler(
                log_queue=log_queue,
                min_level=logging.INFO
            )
            stream_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            )
            global_handler = GlobalBroadcastLogHandler(job_id=job_id)
            global_handler.setFormatter(
                logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
            )

            # 为所有相关日志记录器添加处理器
            main_logger = logging.getLogger('__main__')
            main_logger.addHandler(stream_handler)
            main_logger.addHandler(global_handler)

            # 也添加到实际使用的日志记录器
            core_logger = logging.getLogger('main')
            core_logger.addHandler(stream_handler)
            core_logger.addHandler(global_handler)

            try:
                broadcaster.broadcast(json.dumps({
                    "job_id": job_id, "type": "start",
                    "message": f"[START] 作业 {job_id}: 开始处理文件 {file.filename}",
                    "timestamp": datetime.utcnow().isoformat() + "Z"
                }, ensure_ascii=False))
                yield f"[START] 开始处理文件: {file.filename}\n"

                # 读取Excel文件
                try:
                    df = read_input_excel(temp_input)
                    yield f"[INFO] 读取了 {len(df)} 行数据\n"
                except Exception as e:
                    yield f"[ERROR] 无法读取Excel文件: {str(e)}\n"
                    return

                # 初始化API
                api = await get_github_api()
                yield "[INFO] GitHub API 客户端已初始化\n"

                # 处理仓库（带流式日志）
                yield "[INFO] 开始处理字体...\n" if font else "[INFO] 开始处理仓库...\n"

                # 创建一个任务来处理仓库
                process_task = asyncio.create_task(
                    _process_repositories(api, df, log_queue, font=font)
                )

                # 实时读取日志队列
                while not process_task.done():
                    try:
                        try:
                            log_msg = log_queue.get_nowait()
                            yield f"{log_msg}\n"
                        except asyncio.QueueEmpty:
                            await asyncio.sleep(0.05)
                    except Exception as e:
                        yield f"[ERROR] 日志处理错误: {str(e)}\n"
                        break

                # 等待任务完成
                results = await process_task

                # 输出所有剩余的队列消息
                while True:
                    try:
                        log_msg = log_queue.get_nowait()
                        yield f"{log_msg}\n"
                    except asyncio.QueueEmpty:
                        break

                yield f"[INFO] 处理完成，共处理 {len(results)} 行数据\n"

                # 生成输出
                yield "[INFO] 生成输出文件...\n"
                output_df = _generate_output(results)

                # 保存输出文件
                with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_output:
                    temp_output = tmp_output.name

                with pd.ExcelWriter(temp_output, engine='openpyxl') as writer:
                    output_df.to_excel(writer, sheet_name='分析结果', index=False)

                yield "[INFO] 输出文件已生成\n"

                # 发送邮件
                yield f"[INFO] 正在发送结果到邮箱: {email}\n"
                email_config = None
                if smtp_server or smtp_port:
                    email_config = EmailConfig(
                        smtp_server=smtp_server,
                        smtp_port=smtp_port
                    )

                email_sent = send_analysis_result(
                    recipient_email=email,
                    output_file_path=temp_output,
                    smtp_config=email_config,
                    subject=email_subject
                )

                if email_sent:
                    broadcaster.broadcast(json.dumps({
                        "job_id": job_id, "type": "success",
                        "message": f"[SUCCESS] 作业 {job_id}: 邮件已发送到 {email}",
                        "timestamp": datetime.utcnow().isoformat() + "Z"
                    }, ensure_ascii=False))
                    yield f"[SUCCESS] 邮件已发送到: {email}\n"
                else:
                    yield f"[ERROR] 邮件发送失败，请检查配置\n"

            finally:
                # 移除处理器
                main_logger.removeHandler(stream_handler)
                main_logger.removeHandler(global_handler)
                core_logger.removeHandler(global_handler)

        except Exception as e:
            yield f"[ERROR] 处理请求时出错: {str(e)}\n"
        finally:
            # 清理临时文件
            if temp_input and os.path.exists(temp_input):
                try:
                    os.unlink(temp_input)
                except Exception:
                    pass
            if temp_output and os.path.exists(temp_output):
                try:
                    os.unlink(temp_output)
                except Exception:
                    pass
    
    return StreamingResponse(
        log_generator(),
        media_type="text/plain; charset=utf-8"
    )


@app.post("/api/v1/analyze-stream-download")
async def analyze_with_stream_and_download(
    file: UploadFile = File(...),
    font: FontMode = False,
):
    """
    分析许可证信息，流式返回日志，完成后返回Excel文件
    
    Args:
        file: 上传的Excel文件 (input.xlsx)
        font: 整张表按字体审核（默认 false，按软件包审核）
        
    Returns:
        先流式输出日志，然后返回Excel文件
    """
    temp_input = None
    temp_output = None
    
    try:
        # 创建日志队列（容纳更多日志消息）
        log_queue: asyncio.Queue = asyncio.Queue(maxsize=500)
        
        # 创建临时文件
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_input:
            temp_input = tmp_input.name
            content = await file.read()
            tmp_input.write(content)
            tmp_input.flush()
        
        # 添加流式日志处理器
        stream_handler = AsyncStreamingLogHandler(
            log_queue=log_queue,
            min_level=logging.INFO
        )
        stream_handler.setFormatter(
            logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        )
        
        # 为所有相关日志记录器添加处理器
        main_logger = logging.getLogger('__main__')
        main_logger.addHandler(stream_handler)
        
        # 也添加到实际使用的日志记录器
        core_logger = logging.getLogger('main')
        core_logger.addHandler(stream_handler)
        
        try:
            logger.info(f"接收到文件: {file.filename}, 保存至: {temp_input}")
            
            # 读取Excel文件
            try:
                df = read_input_excel(temp_input)
                logger.info(f"读取了 {len(df)} 行数据")
            except Exception as e:
                raise HTTPException(
                    status_code=400, 
                    detail=f"无法读取Excel文件: {str(e)}"
                )
            
            # 初始化API
            api = await get_github_api()
            
            # 处理仓库
            logger.info("开始处理字体..." if font else "开始处理仓库...")
            results = await _process_repositories(api, df, log_queue, font=font)
            
            # 生成输出
            logger.info("生成输出文件...")
            output_df = _generate_output(results)
            
            # 保存输出文件
            with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as tmp_output:
                temp_output = tmp_output.name
            
            with pd.ExcelWriter(temp_output, engine='openpyxl') as writer:
                output_df.to_excel(writer, sheet_name='分析结果', index=False)
            
            logger.info(f"输出文件已保存: {temp_output}")
            
            # 返回文件，文件发送完成后由 BackgroundTask 删除
            def _cleanup_output_stream(path: str):
                if path and os.path.exists(path):
                    try:
                        os.unlink(path)
                        logger.debug(f"已删除临时输出文件: {path}")
                    except Exception as ex:
                        logger.warning(f"删除临时输出文件失败: {ex}")

            return FileResponse(
                path=temp_output,
                filename=f"output_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                media_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                background=BackgroundTask(_cleanup_output_stream, temp_output)
            )

        finally:
            # 移除处理器
            main_logger.removeHandler(stream_handler)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"处理请求时出错: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"处理失败: {str(e)}"
        )
    finally:
        # 清理临时文件
        if temp_input and os.path.exists(temp_input):
            try:
                os.unlink(temp_input)
                logger.debug(f"已删除临时输入文件: {temp_input}")
            except Exception as e:
                logger.warning(f"删除临时输入文件失败: {e}")



async def _process_repositories(api, df, log_queue=None, *, font: bool = False):
    """按请求选择字体或软件包流程，共用并发限制和进度统计。"""
    from core.github_utils import resolve_input_ref
    import re
    
    sem = asyncio.Semaphore(MAX_CONCURRENCY)
    results = {}
    completed_count = 0
    total_count = len(df)
    lock = asyncio.Lock()
    
    async def log_progress():
        """输出处理进度"""
        progress_pct = (completed_count / total_count * 100) if total_count > 0 else 0
        msg = f"[PROGRESS] 已完成 {completed_count}/{total_count} ({progress_pct:.1f}%)"
        if log_queue:
            try:
                log_queue.put_nowait(msg)
            except:
                pass
        logger.info(msg)
    
    async def finish_row(row, index, *, update_progress=True):
        nonlocal completed_count
        if index in results:
            results[index].update(get_input_metadata(row))
        if update_progress:
            async with lock:
                completed_count += 1
                await log_progress()

    async def process_font(row, index):
        # 与 CLI --font 共用站点分发，失败时也不进入软件包的归档或 purl 回退。
        async with sem:
            name, url = row.get("name"), row.get("github_url")
            try:
                results[index] = await process_font_entry(api, name, row.get("version"), url)
            except Exception as e:
                logger.exception("[FONT] 处理失败 %s: %s", url, e)
                results[index] = {
                    "input_name": name, "input_url": url, "status": "error", "error": str(e),
                }
            await finish_row(row, index)

    async def process_single(row, index, allow_purl_fallback=True):
        async with sem if allow_purl_fallback else nullcontext():
            name = None
            is_hf_pkg = is_huggingface_url(row.get("github_url"))
            link_context = None
            try:
                original_url = row.get("github_url")
                # purl 输入在此翻译为对应生态的注册表 URL，并回填 version / name
                url, version, name = resolve_input_ref(
                    original_url, row.get("version"), row.get("name", None)
                )
                is_hf_pkg = is_huggingface_url(url)
                
                # R registry pages precede generic repository discovery.
                is_conda_pkg = is_conda_package_url(url)
                r_reference = parse_r_reference(url, row.get("package_manager"), name)
                if is_hf_pkg:
                    result = await process_huggingface_repository(url, version, name)
                elif is_conda_pkg:
                    result = await process_conda_package(url, version, name)
                elif r_reference is not None:
                    result = await process_r_package(url, version, name, row.get("package_manager"))

                elif isinstance(url, str) and (
                    url.startswith("https://pub.dev/packages/") or
                    url.startswith("https://pub.dartlang.org/packages/")
                ):
                    logger.info(f"检测到 pub.dev 包 URL: {url}")
                    if log_queue:
                        try:
                            log_queue.put_nowait(f"[INFO] 检测到 pub.dev 包 URL: {url}")
                        except:
                            pass
                    pubdev_info = await get_github_url_from_pubdev(url, version, name)
                    github_url = pubdev_info.get("github_url")
                    github_success = False
                    if github_url:
                        result = await process_github_repository(api, github_url, version, name=name)
                        # Consider GitHub scan successful only when the specific version was found
                        github_success = (
                            result.get("status") == "success"
                            and not result.get("used_default_branch", True)
                        )
                    # Fall back to pub.dev archive when GitHub had no matching version tag
                    # or when no GitHub URL was found at all
                    if not github_success:
                        logger.info(f"GitHub 未找到匹配版本，回退至 pub.dev 压缩包分析: {url}")
                        if log_queue:
                            try:
                                log_queue.put_nowait(f"[INFO] 回退至 pub.dev 压缩包分析: {url}")
                            except:
                                pass
                        result = await process_pubdev_package(url, version, name, pubdev_info)

                # Check if it's a Go package
                elif isinstance(url, str) and (
                    url.startswith("https://pkg.go.dev/") or
                    url.startswith("https://go.dev/") or
                    re.match(r"^go\.[\w\.-]+/", url)
                ):
                    logger.info(f"检测到 Go 包 URL: {url}")
                    if log_queue:
                        try:
                            log_queue.put_nowait(f"[INFO] 检测到 Go 包 URL: {url}")
                        except:
                            pass
                    github_info = await get_github_url_from_pkggo(url, version, name)
                    github_url = github_info.get("github_url")
                    if github_url:
                        result = await process_github_repository(api, github_url, version, name=name)
                    else:
                        result = await process_github_repository(api, url, version, name=name)
                    # GitHub 无对应版本 tag 时，改用 pkg.go.dev 带版本链接（经 proxy 校验有效）
                    if result.get("status") == "success" and result.get("used_default_branch"):
                        versioned_url = await build_versioned_pkggo_license_url(url, version)
                        if versioned_url:
                            logger.info(f"GitHub 无匹配版本 tag，license_files 改用带版本注册表链接: {versioned_url}")
                            result["license_files"] = versioned_url

                elif parse_crates_io_reference(url) is not None:
                    logger.info("检测到 crates.io 包 URL: %s", url)
                    result = await process_crate_repository(url, version)

                elif is_npm_package_url(url):
                    logger.info(f"妫€娴嬪埌 npm 鍖?URL: {url}")
                    if log_queue:
                        try:
                            log_queue.put_nowait(f"[INFO] 妫€娴嬪埌 npm 鍖?URL: {url}")
                        except:
                            pass
                    result = await process_npm_repository(url, version)

                elif is_deb_package_url(url):
                    logger.info(f"检测到 Debian/Ubuntu 包 URL: {url}")
                    if log_queue:
                        try:
                            log_queue.put_nowait(f"[INFO] 检测到 Debian/Ubuntu 包 URL: {url}")
                        except:
                            pass
                    result = await process_deb_package(url, version, name)

                else:
                    if is_maven_repository_url(url, version):
                        logger.info(f"检测到 Maven URL: {url}，优先分析原始仓库 POM")
                        if log_queue:
                            try:
                                log_queue.put_nowait(f"[INFO] 检测到 Maven URL，优先分析 POM: {url}")
                            except:
                                pass
                        result = None
                        maven_analysis = None
                        try:
                            maven_analysis = analyze_maven_repository_url(url, version)
                            result = build_maven_repository_result(
                                maven_analysis,
                                original_url,
                                version,
                                name,
                            )
                        except Exception as e:
                            logger.warning(f"Maven POM 分析失败: {e}")
                            if log_queue:
                                try:
                                    log_queue.put_nowait(f"[WARNING] Maven POM 分析失败: {e}")
                                except:
                                    pass

                        if result is None:
                            logger.info("POM 未提供许可证，回退至源码仓库发现流程")
                            result = await process_github_repository(api, url, version, name=name)
                            if result.get("status") == "success":
                                versioned_url = await build_versioned_maven_license_url(
                                    url, version, analysis=maven_analysis
                                )
                                if versioned_url:
                                    logger.info(f"Maven license_files 统一为带版本注册表链接: {versioned_url}")
                                    result["license_files"] = versioned_url
                    else:
                        result = await process_github_repository(api, url, version, name=name)

                # 归档下载兜底：所有路径都未获取到 license 信息，且 URL 是
                # 源码包直接下载链接时，下载解压后复用 GitHub 分析流程本地分析
                r_archive_url = result.pop("_r_archive_fallback_url", None)
                archive_url = url if is_direct_archive_url(url) else r_archive_url
                if not is_hf_pkg and not is_conda_pkg and is_direct_archive_url(archive_url) and (
                    result.get("status") != "success" or not result.get("license_type")
                ):
                    logger.info(f"现有流程未获取到 license，尝试归档下载兜底分析: {url}")
                    if log_queue:
                        try:
                            log_queue.put_nowait(f"[INFO] 现有流程未获取到 license，尝试归档下载兜底分析: {url}")
                        except:
                            pass
                    archive_result = await process_direct_archive_url(
                        archive_url, version, r_reference.name if r_reference else name, log_queue=log_queue
                    )
                    if archive_result:
                        link_context = result
                        result = archive_result

                result["input_name"] = name
                result["input_url"] = original_url
                results[index] = result

            except Exception as e:
                logger.error(f"处理失败 {row.get('github_url')}: {e}", exc_info=True)
                if log_queue:
                    try:
                        log_queue.put_nowait(f"[ERROR] 处理失败 {row.get('github_url')}: {e}")
                    except:
                        pass
                # 异常场景同样尝试归档下载兜底
                fallback_result = None
                fallback_url, fallback_version, fallback_name = resolve_input_ref(
                    row.get("github_url"), row.get("version"), name
                )
                if not is_huggingface_url(fallback_url) and not is_conda_package_url(fallback_url) and is_direct_archive_url(fallback_url):
                    try:
                        fallback_result = await process_direct_archive_url(
                            fallback_url, fallback_version, fallback_name, log_queue=log_queue
                        )
                    except Exception as e2:
                        logger.warning(f"归档兜底分析也失败 {fallback_url}: {e2}")
                if fallback_result:
                    fallback_result["input_name"] = name
                    fallback_result["input_url"] = row.get("github_url")
                    results[index] = fallback_result
                else:
                    results[index] = {
                        "input_url": row.get("github_url"),
                        "status": "error",
                        "error": str(e),
                        "input_name": name
                    }
            finally:
                if index in results:
                    if allow_purl_fallback and not is_hf_pkg:
                        async def retry(purl):
                            retry_row = row.copy()
                            retry_row["github_url"] = purl
                            await process_single(retry_row, index, allow_purl_fallback=False)
                            return results[index]

                        results[index] = await retry_with_purl(row, results[index], retry)
                        results[index] = await prefer_license_webpage(row, results[index], link_context)
                        results[index]["input_url"] = row.get("github_url")
                        results[index]["input_name"] = name
                # purl 重试沿用原始输入行的进度和并发槽位。
                await finish_row(row, index, update_progress=allow_purl_fallback)
    
    # Process all rows
    worker = process_font if font else process_single
    tasks = [worker(row, idx) for idx, row in df.iterrows()]
    await asyncio.gather(*tasks)
    
    # Return ordered results
    return [results[i] for i in range(len(df)) if i in results]


def _generate_output(results):
    """Generate output DataFrame from results"""
    output_df = pd.DataFrame(results)
    
    # Add concluded_license
    output_df['concluded_license'] = output_df.apply(
        lambda row: get_concluded_license(
            row.get('license_type'),
            row.get('readme_license'),
            row.get('license_file_license'),
            row.get('status'),
        ),
        axis=1
    )
    
    # Extract thirdparty_dirs
    output_df = extract_thirdparty_dirs_column(output_df)
    
    # Append " AND Others" if thirdparty_dirs exist
    def _has_thirdparty(row):
        analysis = row.get("license_analysis")
        if isinstance(analysis, dict):
            dirs = analysis.get("thirdparty_dirs")
            if isinstance(dirs, list) and len(dirs) > 0:
                return True
        tp_col = row.get("thirdparty_dirs")
        return isinstance(tp_col, str) and tp_col.strip() != ""
    
    def _append_others(expr: str) -> str:
        expr = (expr or "").strip()
        if not expr:
            return "Others"
        if not expr.endswith(" AND Others"):
            return f"{expr} AND Others"
        return expr
    
    output_df["concluded_license"] = output_df.apply(
        lambda r: _append_others(r.get("concluded_license"))
        if _has_thirdparty(r) else r.get("concluded_license"),
        axis=1
    )

    output_df["concluded_license_semicolon"] = output_df["concluded_license"].apply(format_concluded_license_semicolon)
    output_df["risk_level"] = output_df["concluded_license"].apply(get_output_risk_levels)

    # Ensure license_text column always exists in the output
    if "license_text" not in output_df.columns:
        output_df["license_text"] = None
    if "copyright_notice" not in output_df.columns:
        output_df["copyright_notice"] = None

    for field in INPUT_METADATA_FIELDS:
        if field not in output_df.columns:
            output_df[field] = None

    # Reorder columns
    existing_columns = [col for col in RESULT_COLUMNS_ORDER if col in output_df.columns]
    remaining_columns = [col for col in output_df.columns if col not in existing_columns]
    final_columns = existing_columns + remaining_columns
    output_df = output_df[final_columns]

    return fill_blank_copyright_notices(output_df)


# Mount static files (must be after all route definitions)
_static_dir = Path(__file__).parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


def run_api_server(host: str = "0.0.0.0", port: int = 8000):
    """Run the API server"""
    import uvicorn
    
    logger.info(f"启动API服务器: {host}:{port}")
    uvicorn.run(
        "api:app",
        host=host,
        port=port,
        reload=False,
        log_level="info"
    )


if __name__ == "__main__":
    run_api_server()
