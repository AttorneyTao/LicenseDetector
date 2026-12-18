# 字体扫描

## 入口与范围

整张输入表都是字体时，CLI 和上传 API 可以使用同一套字体处理器。

```bash
uv run main.py --font
```

CLI 读取根目录 `input.xlsx`，结果写入 `outputs/`。通过 API 上传时，在同一次请求中提交 Excel 附件和 `font=true`。五个上传接口均支持，省略参数或传 `false` 时仍按软件包审核。详见[API 使用](API_USAGE.md#字体模式)。

在 `github_url` 填写字体来源网址，例如 `https://fonts.google.com/specimen/Adamina`，建议在 `name` 填写 `Adamina`。字体模式忽略 `version`，GitHub 来源使用默认分支。可选的 `package_manager` 和 `serial_number` 原值透传。

字体与软件包请分表提交。模式只对本次请求生效，启动服务时加 `--font` 不会改变 API 默认值。字体处理失败时保留该行结果，跳过软件包的归档下载、purl 重试和链接优化。

## 站点适配器

分发实现为 [`core/font_utils.py`](../core/font_utils.py)：

| 来源 | 处理方式 | 模型使用 |
| --- | --- | --- |
| GitHub | 复用 `process_github_repository(..., font_mode=True)`，必要时读取自定义字体授权 README | 继承仓库内容分析，可能调用 LLM |
| Google Fonts | 在 google/fonts 的 ofl、apache、ufl、cc-by-sa 目录定位 family，读取实际许可和 METADATA.pb | 专用适配器主要按文件解析，不统一假定 OFL |
| Fontshare | 按官方字体目录中的 license_type、设计者和发布者信息判断 | 专用适配器按目录字段解析 |
| 猫啃网 | 抓取并截取授权片段，再作归一化分析 | 小片段 LLM |
| 其他可抓取站点 | 抓取正文、按关键词窗口截取授权/版权相关部分 | 小片段 LLM |

通用授权片段默认上限为 1800 字符，避免将整页正文直接送模型。GitHub 路径不能笼统标为“全程不调用 LLM”。

Fontshare 的 `itf_ffl` 与 `sil_ofl` 分别对应 ITF Free Font License 和 OFL-1.1，目录中未找到的字体不会自动判为免费。Google Fonts 使用实际目录和文件，不能用当前流行字体许可覆盖历史版本。

## 输出与限制

`license_files` 应指向实际判断所用证据；字体站点可能只有授权页面或自定义条款。`success`、`not_found`、`error`、`pending_font_adapter` 等状态须结合处理器结果和判定理由阅读。

JavaScript 渲染、反爬、列表页地址、目录未收录或来源缺失都会影响结果；当前没有统一浏览器渲染回退。`not_found` 反映来源中未找到记录，不能推定禁止使用或免费。

## 联网抽样脚本

[`test/test_font_adapters.py`](../test/test_font_adapters.py) 会从实际 `input.xlsx` 分层抽样并生成报告，访问网络且可能调用模型。只有确认输入与执行范围后才运行：

```bash
# 每类最多 8 项，总量上限 10
uv run python test/test_font_adapters.py 8 10
```

产物包括 `test/fixtures/font_samples.xlsx` 和 `test/font_report/` 下的 Markdown、Excel 报告。它属于真实样本验证，不能当成无网络、无费用的常规单元测试。
